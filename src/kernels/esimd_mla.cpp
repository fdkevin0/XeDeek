#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_attn_common.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace ad = attn_detail;

namespace {

constexpr int kKvLoraRank = 512;
constexpr int kRopeDim = 64;
constexpr int kRopeHalf = 32;
constexpr int kKvADim = kKvLoraRank + kRopeDim;  // 576
constexpr int kKvGroups = kKvLoraRank / 32;      // 16 Q8_0_G32 groups

inline constexpr auto kLoadProps64 = xedeek::esimd_lsc::kLoadCached64;
inline constexpr auto kLoadProps32 = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kLoadProps8 = xedeek::esimd_lsc::kLoadCached8;
inline constexpr auto kLoadStream64 = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kLoadStream32 = xedeek::esimd_lsc::kLoadStream32;
inline constexpr auto kStoreProps64 = xedeek::esimd_lsc::kStoreStream64;
inline constexpr auto kStoreProps32 = xedeek::esimd_lsc::kStoreStream32;
inline constexpr auto kStoreProps8 = xedeek::esimd_lsc::kStoreStream8;

ESIMD_INLINE esimd::simd<float, 64> apply_rope_64(esimd::simd<float, 64> x,
                                                  const esimd::simd<float, 32>& c,
                                                  const esimd::simd<float, 32>& s,
                                                  int rope_interleave) {
  esimd::simd<float, 32> x0, x1;
  if (rope_interleave != 0) {
    x0 = x.select<32, 2>(0);
    x1 = x.select<32, 2>(1);
  } else {
    x0 = x.select<32, 1>(0);
    x1 = x.select<32, 1>(32);
  }
  esimd::simd<float, 64> rot;
  rot.select<32, 1>(0) = x0 * c - x1 * s;
  rot.select<32, 1>(32) = x1 * c + x0 * s;
  return rot;
}

ESIMD_INLINE void rope_64_load_store(const sycl::half* src, sycl::half* dst,
                                     const esimd::simd<float, 32>& c,
                                     const esimd::simd<float, 32>& s, int rope_interleave) {
  const esimd::simd<float, kRopeDim> v = esimd::block_load<sycl::half, kRopeDim>(src, kLoadProps64);
  esimd::block_store<sycl::half, kRopeDim>(
      dst, esimd::simd<sycl::half, kRopeDim>(apply_rope_64(v, c, s, rope_interleave)),
      kStoreProps64);
}

ESIMD_INLINE esimd::simd<float, 64> prod_f16_64(const sycl::half* a, const sycl::half* b) {
  return esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(a, kLoadProps64)) *
         esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(b, kLoadStream64));
}

template <bool kStreaming>
ESIMD_INLINE esimd::simd<sycl::half, 32> dequant_ckv_g32_h(const int8_t* c_kv_i8,
                                                           const sycl::half* c_kv_sc, int tok,
                                                           int g) {
  const auto* ptr =
      reinterpret_cast<const uint32_t*>(c_kv_i8 + static_cast<size_t>(tok) * kKvLoraRank + g * 32);
  esimd::simd<uint32_t, 8> raw;
  if constexpr (kStreaming) {
    raw = esimd::block_load<uint32_t, 8>(ptr, kLoadStream32);
  } else {
    raw = esimd::block_load<uint32_t, 8>(ptr, kLoadProps32);
  }
  const float sc = static_cast<float>(c_kv_sc[static_cast<size_t>(tok) * kKvGroups + g]);
  return esimd::simd<float, 32>(raw.bit_cast_view<int8_t>()) * sc;
}

ESIMD_INLINE void load_ckv_half256(const int8_t* c_kv_i8, const sycl::half* c_kv_sc, int kv,
                                   int d_half, esimd::simd<uint32_t, 64>& raw,
                                   esimd::simd<sycl::half, 8>& sc_h) {
  raw = esimd::block_load<uint32_t, 64>(
      reinterpret_cast<const uint32_t*>(c_kv_i8 + static_cast<size_t>(kv) * kKvLoraRank +
                                        d_half * 256),
      kLoadProps64);
  sc_h = esimd::block_load<sycl::half, 8>(
      c_kv_sc + static_cast<size_t>(kv) * kKvGroups + d_half * 8, kLoadProps8);
}

using ad::scatter_k_vnni_16;

ESIMD_INLINE void scatter_k_vnni_64(esimd::simd<sycl::half, 64>& ka64,
                                    esimd::simd<sycl::half, 64>& kb64,
                                    const esimd::simd<uint32_t, 8>& p_offs, uint32_t slm_off,
                                    int step_base) {
#pragma unroll
  for (int ds_s = 0; ds_s < 4; ++ds_s) {
    ad::scatter_k_vnni_16(ka64.select<16, 1>(ds_s * 16), kb64.select<16, 1>(ds_s * 16), p_offs,
                          slm_off + static_cast<uint32_t>(step_base + ds_s) * 256u);
  }
}

ESIMD_INLINE void store_v_vnni_8(esimd::simd<sycl::half, 8> va, esimd::simd<sycl::half, 8> vb,
                                 uint32_t slm_off) {
  esimd::simd<sycl::half, 16> vpack;
  vpack.select<8, 2>(0) = va;
  vpack.select<8, 2>(1) = vb;
  esimd::slm_block_store<sycl::half, 16>(slm_off, vpack);
}

template <bool kStreaming>
ESIMD_INLINE void load_pair_f16_64(const sycl::half* base, size_t stride, size_t col_off, int kt0,
                                   int kt1, int limit, esimd::simd<sycl::half, 64>& a,
                                   esimd::simd<sycl::half, 64>& b) {
  a = 0;
  b = 0;
  auto load64 = [&](int kt) SYCL_ESIMD_FUNCTION {
    const sycl::half* p = base + static_cast<size_t>(kt) * stride + col_off;
    if constexpr (kStreaming) return esimd::block_load<sycl::half, 64>(p, kLoadStream64);
    return esimd::block_load<sycl::half, 64>(p, kLoadProps64);
  };
  if (kt0 < limit) a = load64(kt0);
  if (kt1 < limit) b = load64(kt1);
}

template <int kStep>
ESIMD_INLINE esimd::simd<float, kStep> mla_decode_online_softmax(
    esimd::simd<float, kStep> sc, int kv0, int kv_end, float& m_max, float& l_sum,
    esimd::simd<float, 32> (&o_acc)[8]) {
  const esimd::simd<int32_t, kStep> lanes(0, 1);
  const esimd::simd_mask<kStep> invalid = (kv0 + lanes) >= kv_end;
  sc.merge(-1e30f, invalid);
  const float blk_max = esimd::hmax<float>(sc);
  const float new_max = (blk_max > m_max) ? blk_max : m_max;
  if (new_max > m_max) {
    const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) o_acc[g] *= exp_old;
    l_sum *= exp_old;
    m_max = new_max;
  }
  esimd::simd<float, kStep> p = esimd::exp(sc - m_max);
  p.merge(0.0f, invalid);
  l_sum += esimd::reduce<float>(p, std::plus<>{});
  return p;
}

template <int kMQ>
ESIMD_INLINE void mla_init_prefill_state(float (&m_max)[kMQ], float (&l_sum)[kMQ],
                                         esimd::simd<float, kMQ * 8> (&o_tile)[16]) {
#pragma unroll
  for (int r = 0; r < kMQ; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
  }
#pragma unroll
  for (int db = 0; db < 16; ++db) o_tile[db] = 0.0f;
}

// Shared Q @ K^T XMX DPAS step loop used by both absorbed and un-absorbed prefill kernels.
template <int kMQ>
ESIMD_INLINE void mla_dpas_qk_steps(const sycl::half* q_base, int head, int n_heads, int q_stride,
                                    int q_col_offset, int m_thr, int valid_q, uint32_t slm_off,
                                    int b1_step_stride, int ds_begin, int ds_count,
                                    esimd::simd<float, kMQ * 8>& s0,
                                    esimd::simd<float, kMQ * 8>& s1) {
  for (int ds_loc = 0; ds_loc < ds_count; ++ds_loc) {
    const int ds = ds_begin + ds_loc;
    esimd::simd<sycl::half, kMQ * 16> Aa = 0;
#pragma unroll
    for (int r = 0; r < kMQ; ++r) {
      if (r < valid_q) {
        const size_t q_off =
            (static_cast<size_t>(m_thr + r) * n_heads + head) * q_stride + q_col_offset + ds * 16;
        Aa.template select<16, 1>(r * 16) =
            esimd::block_load<sycl::half, 16>(q_base + q_off, kLoadProps32);
      }
    }
    const auto B0 =
        esimd::slm_block_load<sycl::half, 128>(slm_off + static_cast<uint32_t>(ds) * 256u);
    const auto B1 = esimd::slm_block_load<sycl::half, 128>(
        slm_off + static_cast<uint32_t>(b1_step_stride + ds) * 256u);
    s0 = xmx::dpas<8, kMQ, float>(s0, B0, Aa);
    s1 = xmx::dpas<8, kMQ, float>(s1, B1, Aa);
  }
}

template <int kMQ, int kBN, bool kCheckSlab>
ESIMD_INLINE void mla_prefill_online_softmax(esimd::simd<float, kMQ * 8>& s0,
                                             esimd::simd<float, kMQ * 8>& s1, float softmax_scale,
                                             int pos_start, int m_thr, int valid_q, int kv_glob,
                                             int kv_loc, int wg_eff_slab, float (&m_max)[kMQ],
                                             float (&l_sum)[kMQ],
                                             esimd::simd<float, kMQ * 8> (&o_tile)[16],
                                             esimd::simd<sycl::half, kMQ * 16>& p_h) {
  const esimd::simd<int32_t, kBN> lanes16(0, 1);
  s0 *= softmax_scale;
  s1 *= softmax_scale;
#pragma unroll
  for (int r = 0; r < kMQ; ++r) {
    const int q_pos = pos_start + m_thr + r;
    if (r < valid_q && kv_glob <= q_pos) {
      esimd::simd<float, kBN> sc;
      sc.template select<8, 1>(0) = s0.template select<8, 1>(r * 8);
      sc.template select<8, 1>(8) = s1.template select<8, 1>(r * 8);
      esimd::simd_mask<kBN> invalid = (kv_glob + lanes16) > q_pos;
      if constexpr (kCheckSlab) invalid |= ((kv_loc + lanes16) >= wg_eff_slab);
      const esimd::simd<float, kBN> p =
          ad::prefill_online_softmax_row<kBN, kMQ, 16>(sc, invalid, r, m_max, l_sum, o_tile);
      p_h.template select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p);
    }
  }
}

template <int kMQ>
ESIMD_INLINE void mla_prefill_dpas_v(uint32_t slc_base,
                                     const esimd::simd<sycl::half, kMQ * 16>& p_h,
                                     esimd::simd<float, kMQ * 8> (&o_tile)[16]) {
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    const auto Bv =
        esimd::slm_block_load<sycl::half, 128>(slc_base + static_cast<uint32_t>(db) * 256u);
    o_tile[db] = xmx::dpas<8, kMQ, float>(o_tile[db], Bv, p_h);
  }
}

template <int kMQ>
ESIMD_INLINE void mla_prefill_store_o_f16(esimd::simd<float, kMQ * 8> (&o_tile)[16],
                                          const float (&l_sum)[kMQ], int valid_q, int m_thr,
                                          int n_heads, int head, int d_stride, size_t d_off,
                                          sycl::half* out_ptr) {
#pragma unroll
  for (int r = 0; r < kMQ; ++r) {
    if (r < valid_q) {
      const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
      esimd::simd<sycl::half, 128> out_h;
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        out_h.select<8, 1>(db * 8) =
            esimd::simd<sycl::half, 8>(o_tile[db].template select<8, 1>(r * 8) * inv_l);
      }
      esimd::block_store<sycl::half, 128>(
          out_ptr + (static_cast<size_t>(m_thr + r) * n_heads + head) * d_stride + d_off, out_h,
          kStoreProps64);
    }
  }
}

template <int kSplits, bool kProps64>
ESIMD_INLINE void mla_split_reduce_vec(const float* part_l, const float* part_m,
                                       const float* part_o, size_t base_s, int dim_off,
                                       float& g_sum, esimd::simd<float, 16>& g_o) {
  esimd::simd<float, kSplits> pl, pm;
  if constexpr (kProps64) {
    pl = esimd::block_load<float, kSplits>(part_l + base_s, kLoadProps64);
    pm = esimd::block_load<float, kSplits>(part_m + base_s, kLoadProps64);
  } else {
    pl = esimd::block_load<float, kSplits>(part_l + base_s, kLoadProps32);
    pm = esimd::block_load<float, kSplits>(part_m + base_s, kLoadProps32);
  }
  const esimd::simd_mask<kSplits> active = pl > 0.0f;
  pm.merge(-1e30f, !active);
  const float g_max = esimd::hmax<float>(pm);
  auto w = esimd::exp(pm - g_max);
  w.merge(0.0f, !active);
  g_sum = esimd::reduce<float>(pl * w, std::plus<>{});
  const float* po_base = part_o + base_s * kKvLoraRank + dim_off;
  for (int sp = 0; sp < kSplits; sp += 4) {
    const auto p0 = esimd::block_load<float, 16>(po_base + (sp + 0) * kKvLoraRank, kLoadStream64);
    const auto p1 = esimd::block_load<float, 16>(po_base + (sp + 1) * kKvLoraRank, kLoadStream64);
    const auto p2 = esimd::block_load<float, 16>(po_base + (sp + 2) * kKvLoraRank, kLoadStream64);
    const auto p3 = esimd::block_load<float, 16>(po_base + (sp + 3) * kKvLoraRank, kLoadStream64);
    g_o += p0 * static_cast<float>(w[sp + 0]) + p1 * static_cast<float>(w[sp + 1]) +
           p2 * static_cast<float>(w[sp + 2]) + p3 * static_cast<float>(w[sp + 3]);
  }
}

ESIMD_INLINE void mla_router_topk_simd64(esimd::simd<float, 64>& ch,
                                         const esimd::simd<float, 64>& sc, int top_k,
                                         int32_t (&ids_buf)[16], float (&wts_buf)[16],
                                         float& sum_w) {
  const esimd::simd<int32_t, 64> idx64(0, 1);
  for (int k = 0; k < top_k; ++k) {
    const float best_v = esimd::hmax<float>(ch);
    esimd::simd<int32_t, 64> cand = 256;
    cand.merge(idx64, ch == best_v);
    const int best_e = esimd::hmin<int32_t>(cand);
    ch[best_e] = -1e30f;
    ids_buf[k] = best_e;
    const float uw = sc[best_e];
    wts_buf[k] = uw;
    sum_w += uw;
  }
}

template <typename GetCh, typename SetCh, typename GetSc, typename GetGrp, typename SetGrp>
ESIMD_INLINE void mla_router_group_mask_and_topk(GetCh&& get_ch, SetCh&& set_ch, GetSc&& get_sc,
                                                 GetGrp&& get_grp, SetGrp&& set_grp,
                                                 int num_experts, int top_k, int n_group,
                                                 int topk_group, int32_t (&ids_buf)[16],
                                                 float (&wts_buf)[16], float& sum_w) {
  if (n_group > 1 && topk_group < n_group) {
    const int g_size = num_experts / n_group;
    for (int g = 0; g < n_group; ++g) {
      float m1 = -1e30f, m2 = -1e30f;
      const int base = g * g_size;
      for (int j = 0; j < g_size; ++j) {
        const float v = get_ch(base + j);
        if (v > m1) {
          m2 = m1;
          m1 = v;
        } else if (v > m2) {
          m2 = v;
        }
      }
      set_grp(g, m1 + m2);
    }
    uint32_t keep_mask = 0u;
    for (int k = 0; k < topk_group; ++k) {
      int best_g = 0;
      float best_v = -1e30f;
      for (int g = 0; g < n_group; ++g) {
        if ((keep_mask & (1u << g)) == 0u) {
          const float gs = get_grp(g);
          if (gs > best_v) {
            best_v = gs;
            best_g = g;
          }
        }
      }
      keep_mask |= (1u << best_g);
    }
    for (int g = 0; g < n_group; ++g) {
      if ((keep_mask & (1u << g)) == 0u) {
        for (int j = 0; j < g_size; ++j) set_ch(g * g_size + j, -1e30f);
      }
    }
  }
  for (int k = 0; k < top_k; ++k) {
    int best_e = 0;
    float best_v = -1e30f;
    for (int e = 0; e < num_experts; ++e) {
      const float v = get_ch(e);
      if (v > best_v) {
        best_v = v;
        best_e = e;
      }
    }
    set_ch(best_e, -1e30f);
    ids_buf[k] = best_e;
    const float uw = get_sc(best_e);
    wts_buf[k] = uw;
    sum_w += uw;
  }
}

ESIMD_INLINE void mla_router_write_outputs(const int32_t (&ids_buf)[16], const float (&wts_buf)[16],
                                           float sum_w, int top_k, int norm_topk_prob,
                                           float routed_scaling_factor, int32_t* out_ids,
                                           float* out_wts, int32_t* out_keff_ptr) {
  const float scale =
      (norm_topk_prob != 0) ? (routed_scaling_factor / (sum_w + 1e-20f)) : routed_scaling_factor;
  for (int k = 0; k < top_k; ++k) {
    out_ids[k] = ids_buf[k];
    out_wts[k] = wts_buf[k] * scale;
  }
  if (out_keff_ptr != nullptr) *out_keff_ptr = top_k;
}

ESIMD_INLINE esimd::simd<float, 64> load_w_uk_g64(const int8_t* w_uk_t_q8,
                                                  const sycl::half* w_uk_t_sc, int head, int row,
                                                  int d_nope, int num_g, int g) {
  const size_t w_off = (static_cast<size_t>(head) * kKvLoraRank + row) * d_nope + g * 64;
  const size_t s_off = (static_cast<size_t>(head) * kKvLoraRank + row) * num_g + g;
  auto w_raw = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(w_uk_t_q8 + w_off),
                                               kLoadStream64);
  return esimd::simd<float, 64>(w_raw.bit_cast_view<int8_t>()) *
         static_cast<float>(w_uk_t_sc[s_off]);
}

template <bool SINGLE_SPLIT>
inline sycl::event launch_mla_absorbed_decode_impl(sycl::queue& q, const sycl::half* q_abs,
                                                   const sycl::half* q_b, const int8_t* c_kv_i8,
                                                   const sycl::half* c_kv_sc,
                                                   const sycl::half* k_pe_f16, sycl::half* o_latent,
                                                   float* part_o, float* part_m, float* part_l,
                                                   int m, int pos_start, int n_heads, int d_nope,
                                                   float softmax_scale, int num_splits) {
  const int wg_h = SINGLE_SPLIT ? ((n_heads <= 32) ? n_heads : 32)
                                : ((n_heads <= 16) ? 16 : ((n_heads <= 32) ? n_heads : 32));
  const int local_sz = wg_h * 2;
  const int num_h_wgs = (n_heads + wg_h - 1) / wg_h;
  const ::xedeek::MlaAbsorbedDecodeParams prm{
      q_abs,
      q_b,
      c_kv_i8,
      c_kv_sc,
      k_pe_f16,
      SINGLE_SPLIT ? o_latent : nullptr,
      SINGLE_SPLIT ? nullptr : part_o,
      SINGLE_SPLIT ? nullptr : part_m,
      SINGLE_SPLIT ? nullptr : part_l,
      num_h_wgs,
      wg_h,
      n_heads,
      pos_start,
      num_splits,
      d_nope + kRopeDim,
      d_nope,
      softmax_scale,
  };
  if constexpr (SINGLE_SPLIT) {
    constexpr int kStep = 4;
    constexpr uint32_t kSlmBufBytes = 32u * 2u * 4u * sizeof(float);

    return q.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(static_cast<size_t>(m * num_h_wgs), static_cast<size_t>(num_splits),
                           static_cast<size_t>(local_sz)),
            sycl::range<3>(1u, 1u, static_cast<size_t>(local_sz))),
        [prm](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<2u * kSlmBufBytes>();
          const int wg_mh = static_cast<int>(item.get_group(0));
          const int tok = wg_mh / prm.num_h_wgs;
          const int h_blk = wg_mh % prm.num_h_wgs;
          const int lid = static_cast<int>(item.get_local_id(2));
          const int h_loc = lid >> 1, d_half = lid & 1;
          const int h = h_blk * prm.wg_h + h_loc;
          const bool active_h = h < prm.n_heads;
          const int kv_len = prm.pos_start + tok + 1;
          const sycl::half* c_kv_sc_p = static_cast<const sycl::half*>(prm.c_kv_sc);
          const sycl::half* k_pe_p = static_cast<const sycl::half*>(prm.k_pe_f16);

          float m_max = -1e30f, l_sum = 0.0f;
          esimd::simd<float, 32> o_acc[8];
#pragma unroll
          for (int g = 0; g < 8; ++g) o_acc[g] = 0.0f;

          esimd::simd<sycl::half, 32> q_abs_h[8];
          esimd::simd<sycl::half, kRopeDim> q_pe_h = 0;
          if (active_h) {
            const sycl::half* q_ptr = static_cast<const sycl::half*>(prm.q_abs) +
                                      (static_cast<size_t>(tok) * prm.n_heads + h) * kKvLoraRank +
                                      d_half * 256;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              q_abs_h[g] = esimd::block_load<sycl::half, 32>(q_ptr + g * 32, kLoadProps64);
            }
            if (d_half == 0) {
              q_pe_h = esimd::block_load<sycl::half, kRopeDim>(
                  static_cast<const sycl::half*>(prm.q_b) +
                      (static_cast<size_t>(tok) * prm.n_heads + h) * prm.d_qk + prm.d_nope,
                  kLoadProps64);
            }
          }

          const uint32_t my_slm_rel = static_cast<uint32_t>(h_loc * 2 + d_half) * 16u;
          const uint32_t pair_slm_rel = static_cast<uint32_t>(h_loc * 2) * 16u;
          int iter = 0;

          for (int kv0 = 0; kv0 < kv_len; kv0 += kStep, ++iter) {
            const uint32_t buf_off = static_cast<uint32_t>(iter & 1) * kSlmBufBytes;
            esimd::simd<float, 4> part_s = 0.0f;
            if (active_h) {
#pragma nounroll
              for (int t = 0; t < 4; ++t) {
                const int kv = kv0 + t;
                if (kv < kv_len) {
                  esimd::simd<uint32_t, 64> raw;
                  esimd::simd<sycl::half, 8> sc_h;
                  load_ckv_half256(prm.c_kv_i8, c_kv_sc_p, kv, d_half, raw, sc_h);
                  esimd::simd<float, 32> dot_acc = 0.0f;
                  if (d_half == 0) {
                    auto kp_h = esimd::block_load<sycl::half, kRopeDim>(
                        k_pe_p + static_cast<size_t>(kv) * kRopeDim, kLoadProps64);
                    dot_acc = esimd::simd<float, 32>(q_pe_h.select<32, 1>(0)) *
                                  esimd::simd<float, 32>(kp_h.select<32, 1>(0)) +
                              esimd::simd<float, 32>(q_pe_h.select<32, 1>(32)) *
                                  esimd::simd<float, 32>(kp_h.select<32, 1>(32));
                  }
                  auto bytes = raw.bit_cast_view<int8_t>();
#pragma unroll
                  for (int g = 0; g < 8; ++g) {
                    const float sg = static_cast<float>(static_cast<sycl::half>(sc_h[g]));
                    dot_acc += (esimd::simd<float, 32>(q_abs_h[g]) * sg) *
                               esimd::simd<float, 32>(bytes.select<32, 1>(g * 32));
                  }
                  part_s[t] = esimd::reduce<float>(dot_acc, std::plus<>{});
                }
              }
              esimd::slm_block_store<float, 4>(buf_off + my_slm_rel, part_s);
            }
            esimd::barrier();
            if (active_h) {
              const auto sc4 = (esimd::slm_block_load<float, 4>(buf_off + pair_slm_rel) +
                                esimd::slm_block_load<float, 4>(buf_off + pair_slm_rel + 16u)) *
                               prm.softmax_scale;
              const auto p4 = mla_decode_online_softmax<4>(sc4, kv0, kv_len, m_max, l_sum, o_acc);
#pragma nounroll
              for (int t = 0; t < 4; ++t) {
                const int kv = kv0 + t;
                if (kv < kv_len) {
                  const float pt = static_cast<float>(p4[t]);
                  esimd::simd<uint32_t, 64> raw;
                  esimd::simd<sycl::half, 8> sc_h;
                  load_ckv_half256(prm.c_kv_i8, c_kv_sc_p, kv, d_half, raw, sc_h);
                  auto bytes = raw.bit_cast_view<int8_t>();
#pragma unroll
                  for (int g = 0; g < 8; ++g) {
                    const float w = pt * static_cast<float>(static_cast<sycl::half>(sc_h[g]));
                    o_acc[g] += esimd::simd<float, 32>(bytes.select<32, 1>(g * 32)) * w;
                  }
                }
              }
            }
          }
          if (active_h) {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const size_t dst_base =
                (static_cast<size_t>(tok) * prm.n_heads + h) * kKvLoraRank + d_half * 256;
            sycl::half* o_lat_p = static_cast<sycl::half*>(prm.o_latent);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              esimd::simd<sycl::half, 64> out64;
              out64.select<32, 1>(0) = esimd::simd<sycl::half, 32>(o_acc[p * 2] * inv_l);
              out64.select<32, 1>(32) = esimd::simd<sycl::half, 32>(o_acc[p * 2 + 1] * inv_l);
              esimd::block_store<sycl::half, 64>(o_lat_p + dst_base + p * 64, out64, kStoreProps64);
            }
          }
        });
  } else {
    constexpr int kBN = 8;
    constexpr uint32_t kKvSlmOff = 0u, kKpeSlmOff = 16384u, kPartSlmOff = 18432u;

    return q.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(static_cast<size_t>(m * num_h_wgs), static_cast<size_t>(num_splits),
                           static_cast<size_t>(local_sz)),
            sycl::range<3>(1u, 1u, static_cast<size_t>(local_sz))),
        [prm](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<20480u>();
          const int wg_mh = static_cast<int>(item.get_group(0));
          const int tok = wg_mh / prm.num_h_wgs;
          const int h_blk = wg_mh % prm.num_h_wgs;
          const int sp = static_cast<int>(item.get_group(1));
          const int lid = static_cast<int>(item.get_local_id(2));
          const int h_loc = lid >> 1, d_half = lid & 1;
          const int h = h_blk * prm.wg_h + h_loc;
          const bool active_h = h < prm.n_heads;

          const int kv_len = prm.pos_start + tok + 1;
          const int steps_per_split =
              ((kv_len + kBN - 1) / kBN + prm.num_splits - 1) / prm.num_splits;
          const int t_begin = sp * steps_per_split * kBN;
          const int t_end_raw = t_begin + steps_per_split * kBN;
          const int t_end = (t_end_raw < kv_len) ? t_end_raw : kv_len;

          const int ld_t = lid >> 2, ld_q = lid & 3;
          const uint32_t ld_kv_slm =
              kKvSlmOff + static_cast<uint32_t>(ld_t * kKvLoraRank + ld_q * 128) * 4u;
          const uint32_t ld_kpe_slm = kKpeSlmOff + static_cast<uint32_t>(ld_t * kRopeDim) * 4u;

          float m_max = -1e30f, l_sum = 0.0f;
          esimd::simd<float, 32> o_acc[8], q_abs_f[8];
#pragma unroll
          for (int g = 0; g < 8; ++g) o_acc[g] = 0.0f;
          esimd::simd<float, 32> q_pe_f0 = 0.0f, q_pe_f1 = 0.0f;
          if (active_h && t_begin < t_end) {
            const sycl::half* q_ptr = static_cast<const sycl::half*>(prm.q_abs) +
                                      (static_cast<size_t>(tok) * prm.n_heads + h) * kKvLoraRank +
                                      d_half * 256;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              q_abs_f[g] = esimd::block_load<sycl::half, 32>(q_ptr + g * 32, kLoadProps64);
            }
            if (d_half == 0) {
              auto qp_h = esimd::block_load<sycl::half, kRopeDim>(
                  static_cast<const sycl::half*>(prm.q_b) +
                      (static_cast<size_t>(tok) * prm.n_heads + h) * prm.d_qk + prm.d_nope,
                  kLoadProps64);
              q_pe_f0 = qp_h.select<32, 1>(0);
              q_pe_f1 = qp_h.select<32, 1>(32);
            }
          }

          const uint32_t my_part_slm =
              kPartSlmOff + static_cast<uint32_t>(h_loc * 2 + d_half) * 32u;
          const uint32_t pair_part_slm = kPartSlmOff + static_cast<uint32_t>(h_loc * 2) * 32u;
          const uint32_t half_dim_bytes = static_cast<uint32_t>(d_half * 256) * 4u;
          const sycl::half* c_kv_sc_p = static_cast<const sycl::half*>(prm.c_kv_sc);
          const sycl::half* k_pe_p = static_cast<const sycl::half*>(prm.k_pe_f16);

          for (int kv0 = t_begin; kv0 < t_end; kv0 += kBN) {
            if (lid < 32 && kv0 + ld_t < t_end) {
              const int kv = kv0 + ld_t;
              auto raw = esimd::block_load<uint32_t, 32>(
                  reinterpret_cast<const uint32_t*>(
                      prm.c_kv_i8 + static_cast<size_t>(kv) * kKvLoraRank + ld_q * 128),
                  kLoadStream64);
              esimd::simd<float, 4> sc = esimd::block_load<sycl::half, 4>(
                  c_kv_sc_p + static_cast<size_t>(kv) * kKvGroups + ld_q * 4, kLoadProps8);
              auto bytes = raw.bit_cast_view<int8_t>();
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                esimd::slm_block_store<float, 32>(
                    ld_kv_slm + static_cast<uint32_t>(g) * 128u,
                    esimd::simd<float, 32>(bytes.select<32, 1>(g * 32)) *
                        static_cast<float>(sc[g]));
              }
              if (ld_q == 0) {
                auto kp = esimd::block_load<sycl::half, kRopeDim>(
                    k_pe_p + static_cast<size_t>(kv) * kRopeDim, kLoadStream64);
                esimd::slm_block_store<float, 32>(ld_kpe_slm,
                                                  esimd::simd<float, 32>(kp.select<32, 1>(0)));
                esimd::slm_block_store<float, 32>(ld_kpe_slm + 128u,
                                                  esimd::simd<float, 32>(kp.select<32, 1>(32)));
              }
            }
            esimd::barrier();
            if (active_h) {
#pragma nounroll
              for (int t = 0; t < kBN; ++t) {
                float dot = 0.0f;
                if (kv0 + t < t_end) {
                  esimd::simd<float, 32> acc0 = 0.0f, acc1 = 0.0f;
                  if (d_half == 0) {
                    const uint32_t kpe_off = kKpeSlmOff + static_cast<uint32_t>(t * kRopeDim) * 4u;
                    acc0 = q_pe_f0 * esimd::slm_block_load<float, 32>(kpe_off);
                    acc1 = q_pe_f1 * esimd::slm_block_load<float, 32>(kpe_off + 128u);
                  }
                  const uint32_t row_off =
                      kKvSlmOff + static_cast<uint32_t>(t * kKvLoraRank) * 4u + half_dim_bytes;
#pragma unroll
                  for (int p = 0; p < 4; ++p) {
                    const uint32_t off = row_off + static_cast<uint32_t>(p) * 256u;
                    acc0 += q_abs_f[p * 2] * esimd::slm_block_load<float, 32>(off);
                    acc1 += q_abs_f[p * 2 + 1] * esimd::slm_block_load<float, 32>(off + 128u);
                  }
                  dot = esimd::reduce<float>(acc0 + acc1, std::plus<>{});
                }
                esimd::slm_scalar_store<float>(my_part_slm + static_cast<uint32_t>(t) * 4u, dot);
              }
            }
            esimd::barrier();
            if (active_h) {
              const auto sc8 = (esimd::slm_block_load<float, kBN>(pair_part_slm) +
                                esimd::slm_block_load<float, kBN>(pair_part_slm + 32u)) *
                               prm.softmax_scale;
              const auto p8 = mla_decode_online_softmax<kBN>(sc8, kv0, t_end, m_max, l_sum, o_acc);
#pragma nounroll
              for (int t = 0; t < kBN; ++t) {
                if (kv0 + t < t_end) {
                  const float pt = static_cast<float>(p8[t]);
                  const uint32_t row_off =
                      kKvSlmOff + static_cast<uint32_t>(t * kKvLoraRank) * 4u + half_dim_bytes;
#pragma unroll
                  for (int g = 0; g < 8; ++g) {
                    o_acc[g] += esimd::slm_block_load<float, 32>(row_off +
                                                                 static_cast<uint32_t>(g) * 128u) *
                                pt;
                  }
                }
              }
            }
            esimd::barrier();
          }
          if (active_h) {
            const size_t mhs = (static_cast<size_t>(tok) * prm.n_heads + h) * prm.num_splits + sp;
            float* dst = prm.part_o + mhs * kKvLoraRank + d_half * 256;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              esimd::block_store<float, 32>(dst + g * 32, o_acc[g], kStoreProps64);
            }
            if (d_half == 0) {
              prm.part_m[mhs] = m_max;
              prm.part_l[mhs] = l_sum;
            }
          }
        });
  }
}

template <bool IS_Q8>
inline sycl::event launch_mla_expand_v_impl(sycl::queue& q, const sycl::half* o_latent,
                                            const uint32_t* kv_b_qw, const sycl::half* kv_b_sc,
                                            sycl::half* o_h, int m, int n_heads, int d_nope,
                                            int d_v) {
  constexpr int kTileN = 16, kGroup = 128, kNumKGroups = 4, kLocalV = 4, kLocal = 16;
  const int num_v_tiles = d_v / kTileN;
  const int head_tile_stride = (d_nope + d_v) / kTileN;
  const int v_tile_offset = d_nope / kTileN;
  const int num_m_tiles = (m + 3) / 4;
  const int num_v_wgs = (num_v_tiles + kLocalV - 1) / kLocalV;

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(num_m_tiles), static_cast<size_t>(n_heads),
                         static_cast<size_t>(num_v_wgs) * kLocal),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<4096u>();
        const int m_blk = static_cast<int>(item.get_group(0));
        const int head = static_cast<int>(item.get_group(1));
        const int v_wg = static_cast<int>(item.get_group(2));
        const int lid = static_cast<int>(item.get_local_id(2));
        const int vt_loc = lid >> 2, kg = lid & 3;
        const int v_tile = v_wg * kLocalV + vt_loc;
        const int m0 = m_blk * 4;
        const int bm_cnt = ((m - m0) < 4) ? (m - m0) : 4;

        esimd::simd<float, kTileN> acc[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] = 0.0f;

        if (v_tile < num_v_tiles) {
          const int global_nt = head * head_tile_stride + v_tile_offset + v_tile;
          const esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
              kv_b_sc + (static_cast<size_t>(global_nt) * kNumKGroups + kg) * kTileN,
              kLoadStream32);
          constexpr size_t kGroupWords = IS_Q8 ? 512u : 256u;

          if (bm_cnt == 1) {
            const size_t x_off =
                (static_cast<size_t>(m0) * n_heads + head) * kKvLoraRank + kg * kGroup;
            const esimd::simd<float, kGroup> xf =
                esimd::block_load<sycl::half, kGroup>(o_latent + x_off, kLoadProps64);
            const uint32_t* w_ptr =
                kv_b_qw + (static_cast<size_t>(global_nt) * kNumKGroups + kg) * kGroupWords;
            if constexpr (IS_Q8) {
              for (int chunk = 0; chunk < 8; ++chunk) {
                auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kLoadStream64);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<int32_t, 16> p = w64.select<16, 1>(sub * 16).bit_cast_view<int32_t>();
                  const int k_loc = chunk * 16 + sub * 4;
                  acc[0] +=
                      esimd::simd<float, 16>((p << 24) >> 24) * static_cast<float>(xf[k_loc]) +
                      esimd::simd<float, 16>((p << 16) >> 24) * static_cast<float>(xf[k_loc + 1]) +
                      esimd::simd<float, 16>((p << 8) >> 24) * static_cast<float>(xf[k_loc + 2]) +
                      esimd::simd<float, 16>(p >> 24) * static_cast<float>(xf[k_loc + 3]);
                }
              }
            } else {
              for (int chunk = 0; chunk < 4; ++chunk) {
                auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kLoadStream64);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  const esimd::simd<uint32_t, 16> pk = w64.select<16, 1>(sub * 16);
                  const int k_loc = chunk * 32 + sub * 8;
#pragma unroll
                  for (int j = 0; j < 8; ++j) {
                    acc[0] +=
                        esimd::simd<float, 16>(
                            esimd::simd<int32_t, 16>((pk >> static_cast<uint32_t>(j * 4)) & 0xFu) -
                            8) *
                        static_cast<float>(xf[k_loc + j]);
                  }
                }
              }
            }
            acc[0] *= sc;
          } else {
            esimd::simd<sycl::half, kGroup> xh[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              xh[b] = (b < bm_cnt)
                          ? esimd::block_load<sycl::half, kGroup>(
                                o_latent +
                                    (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank +
                                    kg * kGroup,
                                kLoadProps64)
                          : esimd::simd<sycl::half, kGroup>(0);
            }
            const uint32_t* w_ptr =
                kv_b_qw + (static_cast<size_t>(global_nt) * kNumKGroups + kg) * kGroupWords;
            if constexpr (IS_Q8) {
              for (int sub = 0; sub < 32; ++sub) {
                auto pk = esimd::block_load<uint32_t, 16>(w_ptr + sub * 16, kLoadStream64);
                auto bytes = pk.bit_cast_view<int8_t>();
                const esimd::simd<float, 16> w0 = bytes.select<16, 4>(0);
                const esimd::simd<float, 16> w1 = bytes.select<16, 4>(1);
                const esimd::simd<float, 16> w2 = bytes.select<16, 4>(2);
                const esimd::simd<float, 16> w3 = bytes.select<16, 4>(3);
                const int k_loc = sub * 4;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                  if (b < bm_cnt) {
                    acc[b] += w0 * static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 0])) +
                              w1 * static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 1])) +
                              w2 * static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 2])) +
                              w3 * static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 3]));
                  }
                }
              }
            } else {
              for (int sub = 0; sub < 16; ++sub) {
                const auto pk = esimd::block_load<uint32_t, 16>(w_ptr + sub * 16, kLoadStream64);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const esimd::simd<float, 16> wf =
                      esimd::simd<int32_t, 16>((pk >> static_cast<uint32_t>(j * 4)) & 0xFu) - 8;
#pragma unroll
                  for (int b = 0; b < 4; ++b) {
                    if (b < bm_cnt) {
                      acc[b] +=
                          wf * static_cast<float>(static_cast<sycl::half>(xh[b][sub * 8 + j]));
                    }
                  }
                }
              }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (b < bm_cnt) acc[b] *= sc;
            }
          }
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (b < bm_cnt) {
            esimd::slm_block_store<float, kTileN>(
                static_cast<uint32_t>(((b * kLocalV + vt_loc) * kNumKGroups + kg) * kTileN) * 4u,
                acc[b]);
          }
        }
        esimd::barrier();
        if (kg == 0 && v_tile < num_v_tiles) {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            if (b < bm_cnt) {
              const uint32_t base =
                  static_cast<uint32_t>((b * kLocalV + vt_loc) * kNumKGroups * kTileN) * 4u;
              esimd::simd<float, kTileN> sum = esimd::slm_block_load<float, kTileN>(base);
#pragma unroll
              for (int s = 1; s < 4; ++s) {
                sum += esimd::slm_block_load<float, kTileN>(base + static_cast<uint32_t>(s) * 64u);
              }
              const size_t o_off =
                  (static_cast<size_t>(m0 + b) * n_heads + head) * d_v + v_tile * kTileN;
              esimd::block_store<sycl::half, kTileN>(
                  o_h + o_off, esimd::simd<sycl::half, kTileN>(sum), kStoreProps32);
            }
          }
        }
      });
}

template <int D_NOPE, int D_V>
inline sycl::event launch_mla_unabsorbed_flash_prefill_slab_impl(
    sycl::queue& q, const sycl::half* q_b, const sycl::half* kv_b, const sycl::half* k_pe_f16,
    float* state_o, float* state_m, float* state_l, sycl::half* o_h, int m, int pos_start,
    int kv_slab_start, int slab_len, int n_heads, float softmax_scale, int is_last_slab) {
  static_assert((D_NOPE == 192 && D_V == 256) || (D_NOPE == 128 && D_V == 128));
  static constexpr int kDQk = D_NOPE + kRopeDim, kDKvb = D_NOPE + D_V, kVHalves = D_V / 128;
  static constexpr int kMQ = 4, kBQ = 64, kQGrps = kBQ / kMQ, kLocal = kQGrps * kVHalves;
  static constexpr int kBN = 16, kQkSteps = kDQk / 16;
  static constexpr uint32_t kKSlmOff = 0u;
  static constexpr uint32_t kVSlmOff = static_cast<uint32_t>(kBN * kDQk * sizeof(sycl::half));
  static constexpr uint32_t kSPartSlmOff =
      kVSlmOff + static_cast<uint32_t>(kBN * D_V * sizeof(sycl::half));
  static constexpr uint32_t kTotalSlmBytes =
      kSPartSlmOff +
      ((kVHalves > 1) ? static_cast<uint32_t>(kQGrps * kVHalves * kMQ * kBN * sizeof(float)) : 0u);
  const int num_q_blocks = (m + kBQ - 1) / kBQ;
  const ::xedeek::MlaFlashPrefillParams prm{
      nullptr,       q_b,     kv_b,    nullptr,       nullptr,  k_pe_f16,
      state_o,       state_m, state_l, o_h,           m,        pos_start,
      n_heads,       0,       0,       kv_slab_start, slab_len, is_last_slab,
      softmax_scale, 0u,
  };

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(n_heads), static_cast<size_t>(num_q_blocks),
                         static_cast<size_t>(kLocal)),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [prm](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int head = static_cast<int>(item.get_group(0));
        const int q_blk = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));
        const int q_grp = (kVHalves > 1) ? (lid >> 1) : lid;
        const int v_half = (kVHalves > 1) ? (lid & 1) : 0;
        const int m_thr = q_blk * kBQ + q_grp * kMQ;
        const int valid_q = (m_thr < prm.m) ? (((prm.m - m_thr) < kMQ) ? (prm.m - m_thr) : kMQ) : 0;
        const int wg_last_m =
            ((q_blk * kBQ + kBQ - 1) < (prm.m - 1)) ? (q_blk * kBQ + kBQ - 1) : (prm.m - 1);
        const int wg_max_q_pos = prm.pos_start + wg_last_m;
        const sycl::half* q_b_p = static_cast<const sycl::half*>(prm.q_b);
        const sycl::half* kv_b_p = static_cast<const sycl::half*>(prm.kv_b);
        const sycl::half* k_pe_p = static_cast<const sycl::half*>(prm.k_pe_f16);
        sycl::half* o_h_p = static_cast<sycl::half*>(prm.out);

        if (wg_max_q_pos < prm.kv_slab_start) {
          if (prm.is_last_slab != 0 && valid_q > 0) {
            for (int r = 0; r < kMQ; ++r) {
              if (r < valid_q) {
                const size_t mh = static_cast<size_t>(m_thr + r) * prm.n_heads + head;
                const float l_r = prm.state_l[mh];
                const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
                const size_t o_off = mh * D_V + static_cast<size_t>(v_half) * 128u;
                esimd::simd<sycl::half, 128> out_h;
                out_h.select<64, 1>(0) = esimd::simd<sycl::half, 64>(
                    esimd::block_load<float, 64>(prm.state_o + o_off, kLoadStream64) * inv_l);
                out_h.select<64, 1>(64) = esimd::simd<sycl::half, 64>(
                    esimd::block_load<float, 64>(prm.state_o + o_off + 64u, kLoadStream64) * inv_l);
                esimd::block_store<sycl::half, 128>(o_h_p + o_off, out_h, kStoreProps64);
              }
            }
          }
          return;
        }

        float m_max[kMQ], l_sum[kMQ];
        esimd::simd<float, kMQ * 8> o_tile[16];
        mla_init_prefill_state<kMQ>(m_max, l_sum, o_tile);

        if (prm.kv_slab_start != 0 && valid_q > 0) {
          for (int r = 0; r < kMQ; ++r) {
            if (r < valid_q) {
              const size_t mh = static_cast<size_t>(m_thr + r) * prm.n_heads + head;
              m_max[r] = prm.state_m[mh];
              l_sum[r] = prm.state_l[mh];
              const size_t o_off = mh * D_V + static_cast<size_t>(v_half) * 128u;
              auto lo = esimd::block_load<float, 64>(prm.state_o + o_off, kLoadStream64);
              auto hi = esimd::block_load<float, 64>(prm.state_o + o_off + 64u, kLoadStream64);
#pragma unroll
              for (int db = 0; db < 8; ++db) {
                o_tile[db].select<8, 1>(r * 8) = lo.select<8, 1>(db * 8);
                o_tile[8 + db].select<8, 1>(r * 8) = hi.select<8, 1>(db * 8);
              }
            }
          }
        }

        const int wg_eff_slab = ((wg_max_q_pos - prm.kv_slab_start + 1) < prm.slab_len)
                                    ? (wg_max_q_pos - prm.kv_slab_start + 1)
                                    : prm.slab_len;
        const size_t kvb_tok_stride = static_cast<size_t>(prm.n_heads) * kDKvb;
        const size_t kvb_head_off = static_cast<size_t>(head) * kDKvb;
        const int t_pair = (kVHalves > 1) ? (lid >> 2) : (lid >> 1);
        const int seg = (kVHalves > 1) ? (lid & 3) : (lid & 1);
        const int k_nb = t_pair >> 2;
        const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(t_pair & 3) * 8u, 32u);

        for (int kv_loc = 0; kv_loc < wg_eff_slab; kv_loc += kBN) {
          const int kv_glob = prm.kv_slab_start + kv_loc;
          const int kt0 = kv_loc + t_pair * 2, kt1 = kt0 + 1;

          if constexpr (kVHalves == 2) {
            esimd::simd<sycl::half, 64> ka64, kb64;
            if (seg < 3) {
              load_pair_f16_64<false>(kv_b_p, kvb_tok_stride, kvb_head_off + seg * 64, kt0, kt1,
                                      wg_eff_slab, ka64, kb64);
            } else {
              load_pair_f16_64<false>(k_pe_p + static_cast<size_t>(prm.kv_slab_start) * kRopeDim,
                                      kRopeDim, 0u, kt0, kt1, wg_eff_slab, ka64, kb64);
            }
            scatter_k_vnni_64(ka64, kb64, p_offs, kKSlmOff, k_nb * kQkSteps + seg * 4);
          } else {
            if (seg == 0) {
              for (int k_half = 0; k_half < 2; ++k_half) {
                esimd::simd<sycl::half, 64> ka64, kb64;
                load_pair_f16_64<false>(kv_b_p, kvb_tok_stride, kvb_head_off + k_half * 64, kt0,
                                        kt1, wg_eff_slab, ka64, kb64);
                scatter_k_vnni_64(ka64, kb64, p_offs, kKSlmOff, k_nb * kQkSteps + k_half * 4);
              }
            } else {
              esimd::simd<sycl::half, 64> pa64, pb64;
              load_pair_f16_64<false>(k_pe_p + static_cast<size_t>(prm.kv_slab_start) * kRopeDim,
                                      kRopeDim, 0u, kt0, kt1, wg_eff_slab, pa64, pb64);
              scatter_k_vnni_64(pa64, pb64, p_offs, kKSlmOff, k_nb * kQkSteps + 8);
            }
          }

          esimd::simd<sycl::half, 64> va64, vb64;
          load_pair_f16_64<false>(kv_b_p, kvb_tok_stride, kvb_head_off + D_NOPE + seg * 64, kt0,
                                  kt1, wg_eff_slab, va64, vb64);
#pragma unroll
          for (int db_s = 0; db_s < 8; ++db_s) {
            store_v_vnni_8(va64.select<8, 1>(db_s * 8), vb64.select<8, 1>(db_s * 8),
                           kVSlmOff + static_cast<uint32_t>(seg * 8 + db_s) * 256u +
                               static_cast<uint32_t>(t_pair) * 32u);
          }
          esimd::barrier();

          const bool thr_active = valid_q > 0 && kv_glob <= (prm.pos_start + m_thr + valid_q - 1);
          esimd::simd<float, kMQ * 8> s0 = 0.0f, s1 = 0.0f;
          if (thr_active) {
            mla_dpas_qk_steps<kMQ>(q_b_p, head, prm.n_heads, kDQk, 0, m_thr, valid_q, kKSlmOff,
                                   kQkSteps, (kVHalves > 1) ? (v_half * 8) : 0,
                                   (kVHalves > 1) ? 8 : kQkSteps, s0, s1);
          }
          if constexpr (kVHalves == 2) {
            const uint32_t my_sp_off =
                kSPartSlmOff + static_cast<uint32_t>(q_grp * 2 + v_half) * 256u;
            esimd::slm_block_store<float, 32>(my_sp_off, s0);
            esimd::slm_block_store<float, 32>(my_sp_off + 128u, s1);
            esimd::barrier();
            if (thr_active) {
              const uint32_t grp_sp_base = kSPartSlmOff + static_cast<uint32_t>(q_grp * 2) * 256u;
              s0 = esimd::slm_block_load<float, 32>(grp_sp_base + 0u) +
                   esimd::slm_block_load<float, 32>(grp_sp_base + 256u);
              s1 = esimd::slm_block_load<float, 32>(grp_sp_base + 128u) +
                   esimd::slm_block_load<float, 32>(grp_sp_base + 384u);
            }
          }
          if (thr_active) {
            esimd::simd<sycl::half, kMQ * 16> p_h = 0;
            mla_prefill_online_softmax<kMQ, kBN, true>(s0, s1, prm.softmax_scale, prm.pos_start,
                                                       m_thr, valid_q, kv_glob, kv_loc, wg_eff_slab,
                                                       m_max, l_sum, o_tile, p_h);
            mla_prefill_dpas_v<kMQ>(kVSlmOff + static_cast<uint32_t>(v_half * 16) * 256u, p_h,
                                    o_tile);
          }
          if (kv_loc + kBN < wg_eff_slab) esimd::barrier();
        }

        if (valid_q > 0) {
          if (prm.is_last_slab != 0) {
            mla_prefill_store_o_f16<kMQ>(o_tile, l_sum, valid_q, m_thr, prm.n_heads, head, D_V,
                                         static_cast<size_t>(v_half) * 128u, o_h_p);
          } else {
            for (int r = 0; r < kMQ; ++r) {
              if (r < valid_q) {
                const size_t mh = static_cast<size_t>(m_thr + r) * prm.n_heads + head;
                if (v_half == 0) {
                  prm.state_m[mh] = m_max[r];
                  prm.state_l[mh] = l_sum[r];
                }
                esimd::simd<float, 64> lo, hi;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                  lo.select<8, 1>(db * 8) = o_tile[db].select<8, 1>(r * 8);
                  hi.select<8, 1>(db * 8) = o_tile[8 + db].select<8, 1>(r * 8);
                }
                const size_t dst_off = mh * D_V + static_cast<size_t>(v_half) * 128u;
                esimd::block_store<float, 64>(prm.state_o + dst_off, lo, kStoreProps64);
                esimd::block_store<float, 64>(prm.state_o + dst_off + 64u, hi, kStoreProps64);
              }
            }
          }
        }
      });
}

}  // namespace

sycl::event launch_mla_rope_kv_write(sycl::queue& q, const sycl::half* kv_a,
                                     const sycl::half* kv_a_norm_w, sycl::half* q_b,
                                     const sycl::half* rope_cos, const sycl::half* rope_sin,
                                     int8_t* c_kv_i8, sycl::half* c_kv_sc, sycl::half* k_pe_f16,
                                     int m, int pos_start, int n_heads, int d_nope, float eps,
                                     int rope_interleave) {
  constexpr int kLocal = 16, kSlice = 32;
  const ::xedeek::MlaRopeKvWriteParams prm{
      kv_a,     kv_a_norm_w, q_b,     rope_cos,          rope_sin, c_kv_i8,         c_kv_sc,
      k_pe_f16, pos_start,   n_heads, d_nope + kRopeDim, d_nope,   rope_interleave, eps,
  };
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [prm](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<64u>();
        const int tok = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const int pos = prm.pos_start + tok;

        const size_t kv_a_base = static_cast<size_t>(tok) * kKvADim;
        const sycl::half* kv_a_p = static_cast<const sycl::half*>(prm.kv_a);
        const esimd::simd<float, kSlice> c_raw =
            esimd::block_load<sycl::half, kSlice>(kv_a_p + kv_a_base + tid * kSlice, kLoadProps64);
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(c_raw * c_raw, std::plus<>{}));
        esimd::barrier();

        const float total_ss =
            esimd::reduce<float>(esimd::slm_block_load<float, 16>(0u), std::plus<>{});
        const float inv_rms = esimd::rsqrt(total_ss * (1.0f / 512.0f) + prm.eps);
        const esimd::simd<float, kSlice> c_norm =
            c_raw * inv_rms *
            esimd::simd<float, kSlice>(esimd::block_load<sycl::half, kSlice>(
                static_cast<const sycl::half*>(prm.kv_a_norm_w) + tid * kSlice, kLoadProps64));

        const float amax = esimd::hmax<float>(esimd::abs(c_norm));
        const float scale = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        esimd::simd<int8_t, kSlice> qb =
            esimd::rnde<int32_t>(esimd::min(esimd::max(c_norm * inv_sc, -127.0f), 127.0f));
        esimd::block_store<uint32_t, 8>(
            reinterpret_cast<uint32_t*>(prm.c_kv_i8 + static_cast<size_t>(pos) * kKvLoraRank +
                                        tid * kSlice),
            qb.bit_cast_view<uint32_t>(), kStoreProps32);
        static_cast<sycl::half*>(prm.c_kv_sc)[static_cast<size_t>(pos) * kKvGroups + tid] =
            static_cast<sycl::half>(scale);

        const esimd::simd<float, kRopeHalf> c = esimd::block_load<sycl::half, kRopeHalf>(
            static_cast<const sycl::half*>(prm.rope_cos) + static_cast<size_t>(pos) * kRopeHalf,
            kLoadProps32);
        const esimd::simd<float, kRopeHalf> s = esimd::block_load<sycl::half, kRopeHalf>(
            static_cast<const sycl::half*>(prm.rope_sin) + static_cast<size_t>(pos) * kRopeHalf,
            kLoadProps32);
        if (tid == 0) {
          rope_64_load_store(
              kv_a_p + kv_a_base + kKvLoraRank,
              static_cast<sycl::half*>(prm.k_pe_f16) + static_cast<size_t>(pos) * kRopeDim, c, s,
              prm.rope_interleave);
        }
        sycl::half* q_b_p = static_cast<sycl::half*>(prm.q_b);
        for (int h = tid; h < prm.n_heads; h += kLocal) {
          sycl::half* qpe_ptr =
              q_b_p + (static_cast<size_t>(tok) * prm.n_heads + h) * prm.d_qk + prm.d_nope;
          rope_64_load_store(qpe_ptr, qpe_ptr, c, s, prm.rope_interleave);
        }
      });
}

sycl::event launch_mla_absorb_q(sycl::queue& q, const sycl::half* q_b, const int8_t* w_uk_t_q8,
                                const sycl::half* w_uk_t_sc, sycl::half* q_abs, int m, int n_heads,
                                int d_nope) {
  constexpr int kLocal = 16, kRowsPerThr = 4;
  constexpr int kWgsPerHead = kKvLoraRank / (kLocal * kRowsPerThr);
  const int num_m_tiles = (m + 3) / 4;
  const int d_qk = d_nope + kRopeDim;
  const int num_g = d_nope / 64;

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(num_m_tiles), static_cast<size_t>(n_heads),
                         static_cast<size_t>(kWgsPerHead) * kLocal),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        const int m_blk = static_cast<int>(item.get_group(0));
        const int head = static_cast<int>(item.get_group(1));
        const int r0 = static_cast<int>(item.get_global_id(2)) * kRowsPerThr;
        const int m0 = m_blk * 4;
        const int bm_cnt = ((m - m0) < 4) ? (m - m0) : 4;

        if (bm_cnt == 1) {
          esimd::simd<float, 64> v_acc[kRowsPerThr];
#pragma unroll
          for (int rr = 0; rr < kRowsPerThr; ++rr) v_acc[rr] = 0.0f;
          for (int g = 0; g < num_g; ++g) {
            const size_t q_off = (static_cast<size_t>(m0) * n_heads + head) * d_qk + g * 64;
            const esimd::simd<float, 64> qf =
                esimd::block_load<sycl::half, 64>(q_b + q_off, kLoadProps64);
#pragma unroll
            for (int rr = 0; rr < kRowsPerThr; ++rr) {
              const int dn = d_nope;
              v_acc[rr] += qf * load_w_uk_g64(w_uk_t_q8, w_uk_t_sc, head, r0 + rr, dn, num_g, g);
            }
          }
          esimd::simd<float, kRowsPerThr> out_f;
#pragma unroll
          for (int rr = 0; rr < kRowsPerThr; ++rr) {
            out_f[rr] = esimd::reduce<float>(v_acc[rr], std::plus<>{});
          }
          esimd::block_store<sycl::half, kRowsPerThr>(
              q_abs + (static_cast<size_t>(m0) * n_heads + head) * kKvLoraRank + r0,
              esimd::simd<sycl::half, kRowsPerThr>(out_f), kStoreProps8);
        } else {
          esimd::simd<float, kRowsPerThr> acc[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) acc[b] = 0.0f;
          for (int g = 0; g < num_g; ++g) {
            esimd::simd<float, 64> qf[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              qf[b] =
                  (b < bm_cnt)
                      ? esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(
                            q_b + (static_cast<size_t>(m0 + b) * n_heads + head) * d_qk + g * 64,
                            kLoadProps64))
                      : esimd::simd<float, 64>(0.0f);
            }
#pragma unroll
            for (int rr = 0; rr < kRowsPerThr; ++rr) {
              const auto wf = load_w_uk_g64(w_uk_t_q8, w_uk_t_sc, head, r0 + rr, d_nope, num_g, g);
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                if (b < bm_cnt) acc[b][rr] += esimd::reduce<float>(qf[b] * wf, std::plus<>{});
              }
            }
          }
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            if (b < bm_cnt) {
              esimd::block_store<sycl::half, kRowsPerThr>(
                  q_abs + (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank + r0,
                  esimd::simd<sycl::half, kRowsPerThr>(acc[b]), kStoreProps8);
            }
          }
        }
      });
}

sycl::event launch_mla_split_reduce(sycl::queue& q, const float* part_o, const float* part_m,
                                    const float* part_l, sycl::half* o_latent, int m, int n_heads,
                                    int num_splits) {
  constexpr int kLocal = 8, kSlice = 16;
  constexpr int kWgsPerHead = kKvLoraRank / (kLocal * kSlice);
  const int total_mh = m * n_heads;

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(total_mh), static_cast<size_t>(kWgsPerHead),
                         static_cast<size_t>(kLocal)),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        const int mh = static_cast<int>(item.get_group(0));
        const int wg_slc = static_cast<int>(item.get_group(1));
        const int tid = static_cast<int>(item.get_local_id(2));
        const int dim_off = (wg_slc * kLocal + tid) * kSlice;
        const size_t base_s = static_cast<size_t>(mh) * num_splits;

        float g_sum = 0.0f;
        esimd::simd<float, kSlice> g_o = 0.0f;
        if (num_splits == 64) {
          mla_split_reduce_vec<64, true>(part_l, part_m, part_o, base_s, dim_off, g_sum, g_o);
        } else if (num_splits == 32) {
          mla_split_reduce_vec<32, false>(part_l, part_m, part_o, base_s, dim_off, g_sum, g_o);
        } else if (num_splits == 16) {
          mla_split_reduce_vec<16, false>(part_l, part_m, part_o, base_s, dim_off, g_sum, g_o);
        } else if (num_splits == 8) {
          mla_split_reduce_vec<8, false>(part_l, part_m, part_o, base_s, dim_off, g_sum, g_o);
        } else {
          float g_max = -1e30f;
          for (int sp = 0; sp < num_splits; ++sp) {
            if (part_l[base_s + sp] > 0.0f && part_m[base_s + sp] > g_max) {
              g_max = part_m[base_s + sp];
            }
          }
          for (int sp = 0; sp < num_splits; ++sp) {
            const float ls = part_l[base_s + sp];
            if (ls > 0.0f) {
              const float w = esimd::exp(part_m[base_s + sp] - g_max);
              g_sum += ls * w;
              g_o += esimd::block_load<float, kSlice>(
                         part_o + (base_s + sp) * kKvLoraRank + dim_off, kLoadStream64) *
                     w;
            }
          }
        }
        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        esimd::block_store<sycl::half, kSlice>(
            o_latent + static_cast<size_t>(mh) * kKvLoraRank + dim_off,
            esimd::simd<sycl::half, kSlice>(g_o * inv), kStoreProps32);
      });
}

sycl::event launch_mla_flash_prefill(sycl::queue& q, const sycl::half* q_abs, const sycl::half* q_b,
                                     const int8_t* c_kv_i8, const sycl::half* c_kv_sc,
                                     const sycl::half* k_pe_f16, sycl::half* o_latent, int m,
                                     int pos_start, int n_heads, int d_nope, float softmax_scale) {
  constexpr int kLocal = 16, kMQ = 4, kBQ = 16, kBN = 16;
  constexpr uint32_t kKvSlmOff = 0u, kKpeSlmOff = 16384u, kSPartSlmOff = 18432u;
  const int num_q_blocks = (m + kBQ - 1) / kBQ;
  const ::xedeek::MlaFlashPrefillParams prm{
      q_abs,   q_b,     nullptr,  c_kv_i8, c_kv_sc,       k_pe_f16, nullptr,
      nullptr, nullptr, o_latent, m,       pos_start,     n_heads,  d_nope + kRopeDim,
      d_nope,  0,       0,        0,       softmax_scale, 0u,
  };

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(n_heads), static_cast<size_t>(num_q_blocks),
                         static_cast<size_t>(kLocal)),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [prm](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<22528u>();
        const int head = static_cast<int>(item.get_group(0));
        const int q_blk = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));
        const int q_grp = lid >> 2, d_slc = lid & 3;
        const int m_thr = q_blk * kBQ + q_grp * kMQ;
        const int valid_q = (m_thr < prm.m) ? (((prm.m - m_thr) < kMQ) ? (prm.m - m_thr) : kMQ) : 0;
        const int wg_last_m =
            ((q_blk * kBQ + kBQ - 1) < (prm.m - 1)) ? (q_blk * kBQ + kBQ - 1) : (prm.m - 1);
        const int wg_max_kv = prm.pos_start + wg_last_m + 1;
        const sycl::half* c_kv_sc_p = static_cast<const sycl::half*>(prm.c_kv_sc);
        const sycl::half* k_pe_p = static_cast<const sycl::half*>(prm.k_pe_f16);
        const sycl::half* q_abs_p = static_cast<const sycl::half*>(prm.q_abs);
        const sycl::half* q_b_p = static_cast<const sycl::half*>(prm.q_b);
        sycl::half* o_lat_p = static_cast<sycl::half*>(prm.out);

        float m_max[kMQ], l_sum[kMQ];
        esimd::simd<float, kMQ * 8> o_tile[16];
        mla_init_prefill_state<kMQ>(m_max, l_sum, o_tile);

        const int k_nb = lid >> 3, k_jpair = (lid >> 1) & 3, k_dh = lid & 1;
        const int v_p = lid >> 1, v_dh = lid & 1;
        const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          const int kt0 = kv0 + k_nb * 8 + k_jpair * 2, kt1 = kt0 + 1;
          for (int g_sub = 0; g_sub < 8; ++g_sub) {
            const int g = k_dh * 8 + g_sub;
            auto ka32 = (kt0 < wg_max_kv) ? dequant_ckv_g32_h<true>(prm.c_kv_i8, c_kv_sc_p, kt0, g)
                                          : esimd::simd<sycl::half, 32>(0);
            auto kb32 = (kt1 < wg_max_kv) ? dequant_ckv_g32_h<true>(prm.c_kv_i8, c_kv_sc_p, kt1, g)
                                          : esimd::simd<sycl::half, 32>(0);
#pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
              scatter_k_vnni_16(ka32.select<16, 1>(hg * 16), kb32.select<16, 1>(hg * 16), p_offs,
                                kKvSlmOff + static_cast<uint32_t>(k_nb * 32 + g * 2 + hg) * 256u);
            }
          }
          if (k_dh == 0) {
            esimd::simd<sycl::half, 64> pa, pb;
            load_pair_f16_64<true>(k_pe_p, kRopeDim, 0u, kt0, kt1, wg_max_kv, pa, pb);
            scatter_k_vnni_64(pa, pb, p_offs, kKpeSlmOff, k_nb * 4);
          }
          esimd::barrier();

          esimd::simd<float, kMQ * 8> s0 = 0.0f, s1 = 0.0f;
          const bool thr_active = valid_q > 0 && kv0 <= (prm.pos_start + m_thr + valid_q - 1);
          if (thr_active) {
            mla_dpas_qk_steps<kMQ>(q_abs_p, head, prm.n_heads, kKvLoraRank, 0, m_thr, valid_q,
                                   kKvSlmOff, 32, d_slc * 8, 8, s0, s1);
            if (d_slc == 0) {
              mla_dpas_qk_steps<kMQ>(q_b_p, head, prm.n_heads, prm.d_qk, prm.d_nope, m_thr, valid_q,
                                     kKpeSlmOff, 4, 0, 4, s0, s1);
            }
          }
          const uint32_t my_sp_off = kSPartSlmOff + static_cast<uint32_t>(q_grp * 4 + d_slc) * 256u;
          esimd::slm_block_store<float, 32>(my_sp_off, s0);
          esimd::slm_block_store<float, 32>(my_sp_off + 128u, s1);
          esimd::barrier();

          esimd::simd<sycl::half, kMQ * 16> p_h = 0;
          if (thr_active) {
            const uint32_t grp_sp_base = kSPartSlmOff + static_cast<uint32_t>(q_grp * 4) * 256u;
            esimd::simd<float, 32> sum0 = esimd::slm_block_load<float, 32>(grp_sp_base + 0u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 256u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 512u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 768u);
            esimd::simd<float, 32> sum1 = esimd::slm_block_load<float, 32>(grp_sp_base + 128u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 384u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 640u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 896u);
            mla_prefill_online_softmax<kMQ, kBN, false>(sum0, sum1, prm.softmax_scale,
                                                        prm.pos_start, m_thr, valid_q, kv0, 0, 0,
                                                        m_max, l_sum, o_tile, p_h);
          }
          esimd::barrier();

          const int vt0 = kv0 + v_p * 2, vt1 = vt0 + 1;
          for (int g_sub = 0; g_sub < 8; ++g_sub) {
            const int g = v_dh * 8 + g_sub;
            auto va32 = (vt0 < wg_max_kv) ? dequant_ckv_g32_h<false>(prm.c_kv_i8, c_kv_sc_p, vt0, g)
                                          : esimd::simd<sycl::half, 32>(0);
            auto vb32 = (vt1 < wg_max_kv) ? dequant_ckv_g32_h<false>(prm.c_kv_i8, c_kv_sc_p, vt1, g)
                                          : esimd::simd<sycl::half, 32>(0);
#pragma unroll
            for (int db_sub = 0; db_sub < 4; ++db_sub) {
              store_v_vnni_8(va32.select<8, 1>(db_sub * 8), vb32.select<8, 1>(db_sub * 8),
                             kKvSlmOff + static_cast<uint32_t>(g * 4 + db_sub) * 256u +
                                 static_cast<uint32_t>(v_p) * 32u);
            }
          }
          esimd::barrier();
          if (thr_active) {
            mla_prefill_dpas_v<kMQ>(kKvSlmOff + static_cast<uint32_t>(d_slc * 16) * 256u, p_h,
                                    o_tile);
          }
          esimd::barrier();
        }
        if (valid_q > 0) {
          mla_prefill_store_o_f16<kMQ>(o_tile, l_sum, valid_q, m_thr, prm.n_heads, head,
                                       kKvLoraRank, static_cast<size_t>(d_slc) * 128u, o_lat_p);
        }
      });
}

sycl::event launch_mla_router_noaux_tc(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* gate_w, const float* e_bias,
                                       int32_t* out_ids, float* out_wts, int32_t* out_keff, int m,
                                       int hidden, int num_experts, int top_k, int n_group,
                                       int topk_group, int norm_topk_prob,
                                       float routed_scaling_factor) {
  constexpr int kLocal = 64;
  constexpr uint32_t kScoreOff = 0u, kChoiceOff = 1024u, kGroupOff = 2048u;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2112u>();
        const int tok = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

        if (tid >= num_experts) {
          esimd::slm_scalar_store<float>(kScoreOff + static_cast<uint32_t>(tid) * 4u, 0.0f);
          esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(tid) * 4u, -1e30f);
        }
        for (int e = tid; e < num_experts; e += kLocal) {
          const sycl::half* w_row = gate_w + static_cast<size_t>(e) * hidden;
          esimd::simd<float, 64> acc0 = 0.0f, acc1 = 0.0f;
          int k = 0;
          for (; k + 128 <= hidden; k += 128) {
            acc0 += prod_f16_64(x_row + k, w_row + k);
            acc1 += prod_f16_64(x_row + k + 64, w_row + k + 64);
          }
          for (; k < hidden; k += 64) acc0 += prod_f16_64(x_row + k, w_row + k);
          const float sig =
              1.0f / (1.0f + esimd::exp(-esimd::reduce<float>(acc0 + acc1, std::plus<>{})));
          const float b = (e_bias != nullptr) ? e_bias[e] : 0.0f;
          esimd::slm_scalar_store<float>(kScoreOff + static_cast<uint32_t>(e) * 4u, sig);
          esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(e) * 4u, sig + b);
        }
        esimd::barrier();

        if (tid == 0) {
          const size_t out_base = static_cast<size_t>(tok) * top_k;
          int32_t ids_buf[16];
          float wts_buf[16], sum_w = 0.0f;
          if (num_experts <= 64 && !(n_group > 1 && topk_group < n_group)) {
            auto ch = esimd::slm_block_load<float, 64>(kChoiceOff);
            const auto sc = esimd::slm_block_load<float, 64>(kScoreOff);
            mla_router_topk_simd64(ch, sc, top_k, ids_buf, wts_buf, sum_w);
          } else {
            mla_router_group_mask_and_topk(
                [&](int idx) SYCL_ESIMD_FUNCTION {
                  return esimd::slm_scalar_load<float>(kChoiceOff +
                                                       static_cast<uint32_t>(idx) * 4u);
                },
                [&](int idx, float v) SYCL_ESIMD_FUNCTION {
                  esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(idx) * 4u, v);
                },
                [&](int idx) SYCL_ESIMD_FUNCTION {
                  return esimd::slm_scalar_load<float>(kScoreOff + static_cast<uint32_t>(idx) * 4u);
                },
                [&](int g) SYCL_ESIMD_FUNCTION {
                  return esimd::slm_scalar_load<float>(kGroupOff + static_cast<uint32_t>(g) * 4u);
                },
                [&](int g, float v) SYCL_ESIMD_FUNCTION {
                  esimd::slm_scalar_store<float>(kGroupOff + static_cast<uint32_t>(g) * 4u, v);
                },
                num_experts, top_k, n_group, topk_group, ids_buf, wts_buf, sum_w);
          }
          const int np = norm_topk_prob;
          const float rsf = routed_scaling_factor;
          mla_router_write_outputs(ids_buf, wts_buf, sum_w, top_k, np, rsf, out_ids + out_base,
                                   out_wts + out_base,
                                   (out_keff != nullptr) ? (out_keff + tok) : nullptr);
        }
      });
}

sycl::event launch_mla_router_logits_m1(sycl::queue& q, const sycl::half* x,
                                        const sycl::half* gate_w, float* out_logits, int hidden,
                                        int num_experts) {
  constexpr int kLocal = 16;
  const int k_chunks = hidden / 64;
  const int chunks_per_thr = (k_chunks + kLocal - 1) / kLocal;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_experts),
                                                         static_cast<size_t>(kLocal)),
                                          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          esimd::slm_init<kLocal * sizeof(float)>();
                          const int e = static_cast<int>(item.get_group(0));
                          const int tid = static_cast<int>(item.get_local_id(1));
                          const int c_begin = tid * chunks_per_thr;
                          int c_end = c_begin + chunks_per_thr;
                          if (c_end > k_chunks) c_end = k_chunks;
                          esimd::simd<float, 64> acc = 0.0f;
                          const sycl::half* w_row = gate_w + static_cast<size_t>(e) * hidden;
                          for (int c = c_begin; c < c_end; ++c)
                            acc += prod_f16_64(x + c * 64, w_row + c * 64);
                          esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                                         esimd::reduce<float>(acc, std::plus<>{}));
                          esimd::barrier();
                          if (tid == 0) {
                            out_logits[e] = esimd::reduce<float>(
                                esimd::slm_block_load<float, kLocal>(0u), std::plus<>{});
                          }
                        });
}

sycl::event launch_mla_router_select_m1(sycl::queue& q, const float* logits, const float* e_bias,
                                        int32_t* out_ids, float* out_wts, int32_t* out_keff,
                                        int num_experts, int top_k, int n_group, int topk_group,
                                        int norm_topk_prob, float routed_scaling_factor) {
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1u), sycl::range<1>(1u)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          int32_t ids_buf[16];
                          float wts_buf[16], sum_w = 0.0f;
                          if (num_experts <= 64 && !(n_group > 1 && topk_group < n_group)) {
                            esimd::simd<float, 64> raw_l = 0.0f, bias_v = 0.0f;
                            if (num_experts == 64) {
                              raw_l = esimd::block_load<float, 64>(logits, kLoadProps64);
                              if (e_bias != nullptr)
                                bias_v = esimd::block_load<float, 64>(e_bias, kLoadProps64);
                            } else {
                              for (int e = 0; e < num_experts; ++e) {
                                raw_l[e] = logits[e];
                                bias_v[e] = (e_bias != nullptr) ? e_bias[e] : 0.0f;
                              }
                            }
                            const esimd::simd<int32_t, 64> idx64(0, 1);
                            const esimd::simd<float, 64> sc = 1.0f / (1.0f + esimd::exp(-raw_l));
                            esimd::simd<float, 64> ch = sc + bias_v;
                            ch.merge(-1e30f, idx64 >= num_experts);
                            mla_router_topk_simd64(ch, sc, top_k, ids_buf, wts_buf, sum_w);
                          } else {
                            float sc_arr[256], ch_arr[256], g_scores[16];
                            for (int e = 0; e < num_experts; ++e) {
                              const float s = 1.0f / (1.0f + esimd::exp(-logits[e]));
                              sc_arr[e] = s;
                              ch_arr[e] = s + ((e_bias != nullptr) ? e_bias[e] : 0.0f);
                            }
                            mla_router_group_mask_and_topk(
                                [&](int idx) SYCL_ESIMD_FUNCTION { return ch_arr[idx]; },
                                [&](int idx, float v) SYCL_ESIMD_FUNCTION { ch_arr[idx] = v; },
                                [&](int idx) SYCL_ESIMD_FUNCTION { return sc_arr[idx]; },
                                [&](int g) SYCL_ESIMD_FUNCTION { return g_scores[g]; },
                                [&](int g, float v) SYCL_ESIMD_FUNCTION { g_scores[g] = v; },
                                num_experts, top_k, n_group, topk_group, ids_buf, wts_buf, sum_w);
                          }
                          const int np = norm_topk_prob;
                          const float rsf = routed_scaling_factor;
                          mla_router_write_outputs(ids_buf, wts_buf, sum_w, top_k, np, rsf, out_ids,
                                                   out_wts, out_keff);
                        });
}

sycl::event launch_mla_silu_mul_f16(sycl::queue& q, const sycl::half* gate, const sycl::half* up,
                                    sycl::half* out, int m, int inter) {
  constexpr int kChunk = 32, kLocal = 16;
  const int num_chunks = inter / kChunk;
  const int num_wgs = (num_chunks + kLocal - 1) / kLocal;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs) * kLocal),
          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= num_chunks) return;
        const size_t off = static_cast<size_t>(tok) * inter + static_cast<size_t>(cid) * kChunk;
        const esimd::simd<float, kChunk> g =
            esimd::block_load<sycl::half, kChunk>(gate + off, kLoadProps32);
        const esimd::simd<float, kChunk> u =
            esimd::block_load<sycl::half, kChunk>(up + off, kLoadProps32);
        esimd::block_store<sycl::half, kChunk>(
            out + off, esimd::simd<sycl::half, kChunk>((g / (1.0f + esimd::exp(-g))) * u),
            kStoreProps32);
      });
}

sycl::event launch_mla_dequant_c_kv(sycl::queue& q, const int8_t* c_kv_i8,
                                    const sycl::half* c_kv_sc, sycl::half* out_f16, int kv_start,
                                    int n_tokens) {
  constexpr int kLocal = kKvGroups;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tokens), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int g = static_cast<int>(item.get_local_id(1));
        const int pos = kv_start + tok;
        const auto h32 = dequant_ckv_g32_h<true>(c_kv_i8, c_kv_sc, pos, g);
        esimd::block_store<sycl::half, 32>(
            out_f16 + static_cast<size_t>(tok) * kKvLoraRank + g * 32, h32, kStoreProps64);
      });
}

void anchor_mla_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_mla_absorbed_decode_impl<true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_mla_absorbed_decode_impl<false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_mla_expand_v_impl<true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_mla_expand_v_impl<false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_mla_unabsorbed_flash_prefill_slab_impl<128, 128>);
  *out++ = reinterpret_cast<void (*)()>(&launch_mla_unabsorbed_flash_prefill_slab_impl<192, 256>);
}

}  // namespace xedeek::kernels
