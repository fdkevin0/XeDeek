#include "kernels/esimd_mla.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr int kKvLoraRank = 512;
constexpr int kRopeDim = 64;
constexpr int kRopeHalf = 32;
constexpr int kKvADim = kKvLoraRank + kRopeDim;  // 576
constexpr int kKvGroups = kKvLoraRank / 32;      // 16 Q8_0_G32 groups

inline constexpr auto kLoadProps64 = xedeek::esimd_lsc::kLoadCached64;
inline constexpr auto kLoadProps32 = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kLoadStream64 = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kLoadStream32 = xedeek::esimd_lsc::kLoadStream32;
inline constexpr auto kStoreProps64 = xedeek::esimd_lsc::kStoreStream64;
inline constexpr auto kStoreProps32 = xedeek::esimd_lsc::kStoreStream32;
inline constexpr auto kStoreProps8 = xedeek::esimd_lsc::kStoreStream8;

ESIMD_INLINE esimd::simd<float, 64> apply_rope_64(esimd::simd<float, 64> x,
                                                  const esimd::simd<float, 32>& c,
                                                  const esimd::simd<float, 32>& s,
                                                  int rope_interleave) {
  esimd::simd<float, 32> x0;
  esimd::simd<float, 32> x1;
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

template <bool SINGLE_SPLIT>
inline sycl::event launch_mla_absorbed_decode_impl(sycl::queue& q, const sycl::half* q_abs,
                                                   const sycl::half* q_b, const int8_t* c_kv_i8,
                                                   const sycl::half* c_kv_sc,
                                                   const sycl::half* k_pe_f16, sycl::half* o_latent,
                                                   float* part_o, float* part_m, float* part_l,
                                                   int m, int pos_start, int n_heads, int d_nope,
                                                   float softmax_scale, int num_splits) {
  constexpr int kGH = 4;
  constexpr int kLocal = 16;
  constexpr int kSlice = 32;  // 16 * 32 = 512
  // 2 tokens * 4 heads * 16 threads * 4B = 512B SLM
  constexpr uint32_t kSlmBytes = 512u;
  const int num_head_groups = n_heads / kGH;
  const int d_qk = d_nope + kRopeDim;

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(m * num_head_groups), static_cast<size_t>(num_splits),
                         static_cast<size_t>(kLocal)),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg_mh = static_cast<int>(item.get_group(0));
        const int tok = wg_mh / num_head_groups;
        const int hg = wg_mh % num_head_groups;
        const int h0 = hg * kGH;
        const int sp = static_cast<int>(item.get_group(1));
        const int tid = static_cast<int>(item.get_local_id(2));

        const int kv_len = pos_start + tok + 1;
        const int chunk = (kv_len + num_splits - 1) / num_splits;
        const int t_begin = sp * chunk;
        const int t_end = ((t_begin + chunk) < kv_len) ? (t_begin + chunk) : kv_len;

        esimd::simd<float, kSlice> q_lat[kGH];
        esimd::simd<float, 16> q_pe[kGH];
        esimd::simd<float, kSlice> o_acc[kGH];
        float m_max[kGH];
        float l_sum[kGH];

#pragma unroll
        for (int gh = 0; gh < kGH; ++gh) {
          const int h = h0 + gh;
          const size_t q_lat_off =
              (static_cast<size_t>(tok) * n_heads + h) * kKvLoraRank + tid * kSlice;
          q_lat[gh] = esimd::simd<float, kSlice>(
                          esimd::block_load<sycl::half, kSlice>(q_abs + q_lat_off, kLoadProps64)) *
                      softmax_scale;
          if (tid < 4) {
            const size_t q_pe_off =
                (static_cast<size_t>(tok) * n_heads + h) * d_qk + d_nope + tid * 16;
            q_pe[gh] = esimd::simd<float, 16>(
                           esimd::block_load<sycl::half, 16>(q_b + q_pe_off, kLoadProps32)) *
                       softmax_scale;
          } else {
            q_pe[gh] = 0.0f;
          }
          o_acc[gh] = 0.0f;
          m_max[gh] = -1e30f;
          l_sum[gh] = 0.0f;
        }

        int t = t_begin;
        // 2-token unrolled loop: 1 barrier per 2 KV tokens, reusing dequantized c_kv directly for V.
        for (; t + 2 <= t_end; t += 2) {
          const size_t i8_off0 = static_cast<size_t>(t) * kKvLoraRank + tid * kSlice;
          const size_t i8_off1 = static_cast<size_t>(t + 1) * kKvLoraRank + tid * kSlice;
          esimd::simd<uint32_t, 8> raw0 = esimd::block_load<uint32_t, 8>(
              reinterpret_cast<const uint32_t*>(c_kv_i8 + i8_off0), kLoadProps32);
          esimd::simd<uint32_t, 8> raw1 = esimd::block_load<uint32_t, 8>(
              reinterpret_cast<const uint32_t*>(c_kv_i8 + i8_off1), kLoadProps32);
          const float sc0 = static_cast<float>(c_kv_sc[static_cast<size_t>(t) * kKvGroups + tid]);
          const float sc1 =
              static_cast<float>(c_kv_sc[static_cast<size_t>(t + 1) * kKvGroups + tid]);
          const esimd::simd<float, kSlice> ckv0 =
              esimd::simd<float, kSlice>(raw0.bit_cast_view<int8_t>()) * sc0;
          const esimd::simd<float, kSlice> ckv1 =
              esimd::simd<float, kSlice>(raw1.bit_cast_view<int8_t>()) * sc1;

          esimd::simd<float, 16> kpe0 = 0.0f;
          esimd::simd<float, 16> kpe1 = 0.0f;
          if (tid < 4) {
            kpe0 = esimd::block_load<sycl::half, 16>(
                k_pe_f16 + static_cast<size_t>(t) * kRopeDim + tid * 16, kLoadProps32);
            kpe1 = esimd::block_load<sycl::half, 16>(
                k_pe_f16 + static_cast<size_t>(t + 1) * kRopeDim + tid * 16, kLoadProps32);
          }

#pragma unroll
          for (int gh = 0; gh < kGH; ++gh) {
            float d0 = esimd::reduce<float>(q_lat[gh] * ckv0, std::plus<>{});
            float d1 = esimd::reduce<float>(q_lat[gh] * ckv1, std::plus<>{});
            if (tid < 4) {
              d0 += esimd::reduce<float>(q_pe[gh] * kpe0, std::plus<>{});
              d1 += esimd::reduce<float>(q_pe[gh] * kpe1, std::plus<>{});
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(gh * 16 + tid) * 4u, d0);
            esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(gh * 16 + tid) * 4u, d1);
          }
          esimd::barrier();

#pragma unroll
          for (int gh = 0; gh < kGH; ++gh) {
            const float score0 = esimd::reduce<float>(
                esimd::slm_block_load<float, 16>(static_cast<uint32_t>(gh) * 64u), std::plus<>{});
            const float score1 = esimd::reduce<float>(
                esimd::slm_block_load<float, 16>(256u + static_cast<uint32_t>(gh) * 64u),
                std::plus<>{});
            const float pair_max = (score0 > score1) ? score0 : score1;
            const float new_max = (pair_max > m_max[gh]) ? pair_max : m_max[gh];
            const float exp_old = (l_sum[gh] > 0.0f) ? esimd::exp(m_max[gh] - new_max) : 0.0f;
            const float p0 = esimd::exp(score0 - new_max);
            const float p1 = esimd::exp(score1 - new_max);
            o_acc[gh] = o_acc[gh] * exp_old + ckv0 * p0 + ckv1 * p1;
            l_sum[gh] = l_sum[gh] * exp_old + p0 + p1;
            m_max[gh] = new_max;
          }
          esimd::barrier();
        }

        // Remainder 1-token tail
        if (t < t_end) {
          const size_t i8_off = static_cast<size_t>(t) * kKvLoraRank + tid * kSlice;
          esimd::simd<uint32_t, 8> raw = esimd::block_load<uint32_t, 8>(
              reinterpret_cast<const uint32_t*>(c_kv_i8 + i8_off), kLoadProps32);
          const float sc = static_cast<float>(c_kv_sc[static_cast<size_t>(t) * kKvGroups + tid]);
          const esimd::simd<float, kSlice> ckv =
              esimd::simd<float, kSlice>(raw.bit_cast_view<int8_t>()) * sc;

          esimd::simd<float, 16> kpe = 0.0f;
          if (tid < 4) {
            kpe = esimd::block_load<sycl::half, 16>(
                k_pe_f16 + static_cast<size_t>(t) * kRopeDim + tid * 16, kLoadProps32);
          }

#pragma unroll
          for (int gh = 0; gh < kGH; ++gh) {
            float d0 = esimd::reduce<float>(q_lat[gh] * ckv, std::plus<>{});
            if (tid < 4) {
              d0 += esimd::reduce<float>(q_pe[gh] * kpe, std::plus<>{});
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(gh * 16 + tid) * 4u, d0);
          }
          esimd::barrier();

#pragma unroll
          for (int gh = 0; gh < kGH; ++gh) {
            const float score = esimd::reduce<float>(
                esimd::slm_block_load<float, 16>(static_cast<uint32_t>(gh) * 64u), std::plus<>{});
            const float new_max = (score > m_max[gh]) ? score : m_max[gh];
            const float exp_old = (l_sum[gh] > 0.0f) ? esimd::exp(m_max[gh] - new_max) : 0.0f;
            const float p0 = esimd::exp(score - new_max);
            o_acc[gh] = o_acc[gh] * exp_old + ckv * p0;
            l_sum[gh] = l_sum[gh] * exp_old + p0;
            m_max[gh] = new_max;
          }
        }

#pragma unroll
        for (int gh = 0; gh < kGH; ++gh) {
          const int h = h0 + gh;
          if constexpr (SINGLE_SPLIT) {
            const float inv = (l_sum[gh] > 0.0f) ? (1.0f / l_sum[gh]) : 0.0f;
            const size_t dst_off =
                (static_cast<size_t>(tok) * n_heads + h) * kKvLoraRank + tid * kSlice;
            esimd::block_store<sycl::half, kSlice>(o_latent + dst_off,
                                                   esimd::simd<sycl::half, kSlice>(o_acc[gh] * inv),
                                                   kStoreProps64);
          } else {
            const size_t mh = static_cast<size_t>(tok) * n_heads + h;
            const size_t mhs = mh * num_splits + sp;
            esimd::block_store<float, kSlice>(part_o + mhs * kKvLoraRank + tid * kSlice, o_acc[gh],
                                              kStoreProps64);
            if (tid == 0) {
              part_m[mhs] = m_max[gh];
              part_l[mhs] = l_sum[gh];
            }
          }
        }
      });
}

template <bool IS_Q8>
inline sycl::event launch_mla_expand_v_impl(sycl::queue& q, const sycl::half* o_latent,
                                            const uint32_t* kv_b_qw, const sycl::half* kv_b_sc,
                                            sycl::half* o_h, int m, int n_heads, int d_nope,
                                            int d_v) {
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr int kNumKGroups = kKvLoraRank / kGroup;  // 4
  constexpr int kLocal = 16;
  const int num_v_tiles = d_v / kTileN;
  const int head_tile_stride = (d_nope + d_v) / kTileN;
  const int v_tile_offset = d_nope / kTileN;
  const int num_m_tiles = (m + 3) / 4;
  const int num_v_wgs = (num_v_tiles + kLocal - 1) / kLocal;

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(num_m_tiles), static_cast<size_t>(n_heads),
                         static_cast<size_t>(num_v_wgs) * kLocal),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        const int m_blk = static_cast<int>(item.get_group(0));
        const int head = static_cast<int>(item.get_group(1));
        const int v_tile = static_cast<int>(item.get_global_id(2));
        if (v_tile >= num_v_tiles) return;

        const int m0 = m_blk * 4;
        const int bm_cnt = ((m - m0) < 4) ? (m - m0) : 4;
        const int global_nt = head * head_tile_stride + v_tile_offset + v_tile;

        esimd::simd<float, kTileN> acc[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] = 0.0f;

        const size_t tile_s_base = static_cast<size_t>(global_nt) * kNumKGroups * kTileN;

        if constexpr (IS_Q8) {
          const size_t tile_w_base = static_cast<size_t>(global_nt) * kNumKGroups * 512u;
          for (int kg = 0; kg < kNumKGroups; ++kg) {
            const esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
                kv_b_sc + tile_s_base + kg * kTileN, kLoadStream32);
            esimd::simd<float, kTileN> grp[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) grp[b] = 0.0f;

            const uint32_t* w_ptr = kv_b_qw + tile_w_base + static_cast<size_t>(kg) * 512u;
            for (int sub = 0; sub < 32; ++sub) {
              esimd::simd<uint32_t, 16> pk =
                  esimd::block_load<uint32_t, 16>(w_ptr + sub * 16, kLoadStream64);
              auto bytes = pk.bit_cast_view<int8_t>();
              const esimd::simd<float, 16> w0 = bytes.select<16, 4>(0);
              const esimd::simd<float, 16> w1 = bytes.select<16, 4>(1);
              const esimd::simd<float, 16> w2 = bytes.select<16, 4>(2);
              const esimd::simd<float, 16> w3 = bytes.select<16, 4>(3);
              const int k_base = kg * kGroup + sub * 4;
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                if (b < bm_cnt) {
                  const size_t x_off =
                      (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank + k_base;
                  const float x0 = static_cast<float>(o_latent[x_off + 0]);
                  const float x1 = static_cast<float>(o_latent[x_off + 1]);
                  const float x2 = static_cast<float>(o_latent[x_off + 2]);
                  const float x3 = static_cast<float>(o_latent[x_off + 3]);
                  grp[b] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                }
              }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (b < bm_cnt) acc[b] += grp[b] * sc;
            }
          }
        } else {
          const size_t tile_w_base = static_cast<size_t>(global_nt) * kNumKGroups * 256u;
          for (int kg = 0; kg < kNumKGroups; ++kg) {
            const esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
                kv_b_sc + tile_s_base + kg * kTileN, kLoadStream32);
            esimd::simd<float, kTileN> grp[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) grp[b] = 0.0f;

            const uint32_t* w_ptr = kv_b_qw + tile_w_base + static_cast<size_t>(kg) * 256u;
            for (int sub = 0; sub < 16; ++sub) {
              const esimd::simd<uint32_t, 16> pk =
                  esimd::block_load<uint32_t, 16>(w_ptr + sub * 16, kLoadStream64);
              const int k_base = kg * kGroup + sub * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const esimd::simd<int32_t, 16> nib =
                    esimd::simd<int32_t, 16>((pk >> static_cast<uint32_t>(j * 4)) & 0xFu) - 8;
                const esimd::simd<float, 16> wf = nib;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                  if (b < bm_cnt) {
                    const size_t x_off =
                        (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank + k_base + j;
                    grp[b] += wf * static_cast<float>(o_latent[x_off]);
                  }
                }
              }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (b < bm_cnt) acc[b] += grp[b] * sc;
            }
          }
        }

#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (b < bm_cnt) {
            const size_t dst_off =
                (static_cast<size_t>(m0 + b) * n_heads + head) * d_v + v_tile * kTileN;
            esimd::block_store<sycl::half, kTileN>(
                o_h + dst_off, esimd::simd<sycl::half, kTileN>(acc[b]), kStoreProps32);
          }
        }
      });
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Fused kv_a RMSNorm + Q8_0_G32 c_kv Write + Interleaved/Half-Split RoPE
// ---------------------------------------------------------------------------
sycl::event launch_mla_rope_kv_write(sycl::queue& q, const sycl::half* kv_a,
                                     const sycl::half* kv_a_norm_w, sycl::half* q_b,
                                     const sycl::half* rope_cos, const sycl::half* rope_sin,
                                     int8_t* c_kv_i8, sycl::half* c_kv_sc, sycl::half* k_pe_f16,
                                     int m, int pos_start, int n_heads, int d_nope, float eps,
                                     int rope_interleave) {
  constexpr int kLocal = 16;
  constexpr int kSlice = 32;  // 16 * 32 = 512
  constexpr uint32_t kSlmBytes = 64u;
  const int d_qk = d_nope + kRopeDim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tok = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const int pos = pos_start + tok;

        // Part A: RMSNorm(kv_a[tok, 0..512]) -> Q8_0_G32 (c_kv_i8, c_kv_sc)
        const size_t kv_a_base = static_cast<size_t>(tok) * kKvADim;
        esimd::simd<float, kSlice> c_raw =
            esimd::block_load<sycl::half, kSlice>(kv_a + kv_a_base + tid * kSlice, kLoadProps64);
        const float partial_ss = esimd::reduce<float>(c_raw * c_raw, std::plus<>{});
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u, partial_ss);
        esimd::barrier();

        const float total_ss =
            esimd::reduce<float>(esimd::slm_block_load<float, 16>(0u), std::plus<>{});
        const float inv_rms = esimd::rsqrt(total_ss * (1.0f / 512.0f) + eps);
        const esimd::simd<float, kSlice> nw =
            esimd::block_load<sycl::half, kSlice>(kv_a_norm_w + tid * kSlice, kLoadProps64);
        const esimd::simd<float, kSlice> c_norm = c_raw * inv_rms * nw;

        const float amax = esimd::hmax<float>(esimd::abs(c_norm));
        const float scale = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        esimd::simd<float, kSlice> qf = c_norm * inv_sc;
        qf = esimd::min(esimd::max(qf, -127.0f), 127.0f);
        esimd::simd<int32_t, kSlice> qi = esimd::rnde<int32_t>(qf);
        esimd::simd<int8_t, kSlice> qb = qi;
        esimd::block_store<uint32_t, 8>(
            reinterpret_cast<uint32_t*>(c_kv_i8 + static_cast<size_t>(pos) * kKvLoraRank +
                                        tid * kSlice),
            qb.bit_cast_view<uint32_t>(), kStoreProps32);
        c_kv_sc[static_cast<size_t>(pos) * kKvGroups + tid] = static_cast<sycl::half>(scale);

        // Load RoPE cos/sin for pos
        const esimd::simd<float, kRopeHalf> c = esimd::block_load<sycl::half, kRopeHalf>(
            rope_cos + static_cast<size_t>(pos) * kRopeHalf, kLoadProps32);
        const esimd::simd<float, kRopeHalf> s = esimd::block_load<sycl::half, kRopeHalf>(
            rope_sin + static_cast<size_t>(pos) * kRopeHalf, kLoadProps32);

        // Part B: k_pe RoPE -> k_pe_f16[pos, 0..64]
        if (tid == 0) {
          const esimd::simd<float, kRopeDim> kpe =
              esimd::block_load<sycl::half, kRopeDim>(kv_a + kv_a_base + kKvLoraRank, kLoadProps64);
          const esimd::simd<float, kRopeDim> krot = apply_rope_64(kpe, c, s, rope_interleave);
          esimd::block_store<sycl::half, kRopeDim>(k_pe_f16 + static_cast<size_t>(pos) * kRopeDim,
                                                   esimd::simd<sycl::half, kRopeDim>(krot),
                                                   kStoreProps64);
        }

        // Part C: in-place q_pe RoPE for every head h
        for (int h = tid; h < n_heads; h += kLocal) {
          sycl::half* qpe_ptr = q_b + (static_cast<size_t>(tok) * n_heads + h) * d_qk + d_nope;
          const esimd::simd<float, kRopeDim> qpe =
              esimd::block_load<sycl::half, kRopeDim>(qpe_ptr, kLoadProps64);
          const esimd::simd<float, kRopeDim> qrot = apply_rope_64(qpe, c, s, rope_interleave);
          esimd::block_store<sycl::half, kRopeDim>(qpe_ptr, esimd::simd<sycl::half, kRopeDim>(qrot),
                                                   kStoreProps64);
        }
      });
}

// ---------------------------------------------------------------------------
// 2. Per-Head Batched Q Absorption GEMV (W_uk_T in Q8_0_G64, d_nope % 64 == 0)
// ---------------------------------------------------------------------------
sycl::event launch_mla_absorb_q(sycl::queue& q, const sycl::half* q_b, const int8_t* w_uk_t_q8,
                                const sycl::half* w_uk_t_sc, sycl::half* q_abs, int m, int n_heads,
                                int d_nope) {
  constexpr int kLocal = 16;
  constexpr int kRowsPerThr = 4;
  constexpr int kWgsPerHead = kKvLoraRank / (kLocal * kRowsPerThr);  // 8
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

        esimd::simd<float, kRowsPerThr> acc[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] = 0.0f;

        for (int g = 0; g < num_g; ++g) {
          esimd::simd<sycl::half, 64> qh[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            if (b < bm_cnt) {
              const size_t q_off = (static_cast<size_t>(m0 + b) * n_heads + head) * d_qk + g * 64;
              qh[b] = esimd::block_load<sycl::half, 64>(q_b + q_off, kLoadProps64);
            } else {
              qh[b] = 0;
            }
          }

#pragma unroll
          for (int rr = 0; rr < kRowsPerThr; ++rr) {
            const int row = r0 + rr;
            const size_t w_off = (static_cast<size_t>(head) * kKvLoraRank + row) * d_nope + g * 64;
            const size_t s_off = (static_cast<size_t>(head) * kKvLoraRank + row) * num_g + g;
            esimd::simd<uint32_t, 16> w_raw = esimd::block_load<uint32_t, 16>(
                reinterpret_cast<const uint32_t*>(w_uk_t_q8 + w_off), kLoadStream64);
            const float sc = static_cast<float>(w_uk_t_sc[s_off]);
            const esimd::simd<float, 64> wf =
                esimd::simd<float, 64>(w_raw.bit_cast_view<int8_t>()) * sc;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (b < bm_cnt) {
                acc[b][rr] +=
                    esimd::reduce<float>(esimd::simd<float, 64>(qh[b]) * wf, std::plus<>{});
              }
            }
          }
        }

    // r0 is always a multiple of 4 (8-byte aligned) and kKvLoraRank (512) % 4 == 0.
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (b < bm_cnt) {
            const size_t dst_off =
                (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank + r0;
            esimd::block_store<sycl::half, kRowsPerThr>(
                q_abs + dst_off, esimd::simd<sycl::half, kRowsPerThr>(acc[b]), kStoreProps8);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 3. Latent-Sliced Split-KV Absorbed FlashDecoding (M = 1..8)
// ---------------------------------------------------------------------------
sycl::event launch_mla_absorbed_decode(sycl::queue& q, const sycl::half* q_abs,
                                       const sycl::half* q_b, const int8_t* c_kv_i8,
                                       const sycl::half* c_kv_sc, const sycl::half* k_pe_f16,
                                       sycl::half* o_latent, float* part_o, float* part_m,
                                       float* part_l, int m, int pos_start, int n_heads, int d_nope,
                                       float softmax_scale, int num_splits) {
  if (num_splits <= 1) {
    return launch_mla_absorbed_decode_impl<true>(q, q_abs, q_b, c_kv_i8, c_kv_sc, k_pe_f16,
                                                 o_latent, part_o, part_m, part_l, m, pos_start,
                                                 n_heads, d_nope, softmax_scale, 1);
  }
  return launch_mla_absorbed_decode_impl<false>(q, q_abs, q_b, c_kv_i8, c_kv_sc, k_pe_f16, o_latent,
                                                part_o, part_m, part_l, m, pos_start, n_heads,
                                                d_nope, softmax_scale, num_splits);
}

// ---------------------------------------------------------------------------
// 4. Online-Softmax Split Reduction ([M, H, S, 512] FP32 -> [M, H, 512] FP16)
// ---------------------------------------------------------------------------
sycl::event launch_mla_split_reduce(sycl::queue& q, const float* part_o, const float* part_m,
                                    const float* part_l, sycl::half* o_latent, int m, int n_heads,
                                    int num_splits) {
  constexpr int kLocal = 16;
  constexpr int kSlice = 32;
  const int total_mh = m * n_heads;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_mh), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int mh = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const size_t base_s = static_cast<size_t>(mh) * num_splits;

        float g_max = -1e30f;
        for (int sp = 0; sp < num_splits; ++sp) {
          const float ls = part_l[base_s + sp];
          if (ls > 0.0f) {
            const float ms = part_m[base_s + sp];
            if (ms > g_max) g_max = ms;
          }
        }

        float g_sum = 0.0f;
        esimd::simd<float, kSlice> g_o = 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) {
          const float ls = part_l[base_s + sp];
          if (ls > 0.0f) {
            const float w = esimd::exp(part_m[base_s + sp] - g_max);
            g_sum += ls * w;
            const esimd::simd<float, kSlice> po = esimd::block_load<float, kSlice>(
                part_o + (base_s + sp) * kKvLoraRank + tid * kSlice, kLoadProps64);
            g_o += po * w;
          }
        }

        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        esimd::block_store<sycl::half, kSlice>(
            o_latent + static_cast<size_t>(mh) * kKvLoraRank + tid * kSlice,
            esimd::simd<sycl::half, kSlice>(g_o * inv), kStoreProps64);
      });
}

// ---------------------------------------------------------------------------
// 5. Per-Head Batched V Expansion GEMV (W_uv directly from kv_b_proj)
// ---------------------------------------------------------------------------
sycl::event launch_mla_expand_v(sycl::queue& q, const sycl::half* o_latent, const uint32_t* kv_b_qw,
                                const sycl::half* kv_b_sc, sycl::half* o_h, int m, int n_heads,
                                int d_nope, int d_v, int is_q8) {
  if (is_q8 != 0) {
    return launch_mla_expand_v_impl<true>(q, o_latent, kv_b_qw, kv_b_sc, o_h, m, n_heads, d_nope,
                                          d_v);
  }
  return launch_mla_expand_v_impl<false>(q, o_latent, kv_b_qw, kv_b_sc, o_h, m, n_heads, d_nope,
                                         d_v);
}

// ---------------------------------------------------------------------------
// 6. XMX DPAS Absorbed Causal FlashPrefill over Compressed 672 B/tok KV Cache
//    16 threads/WG = 4 q_grp (kMQ=4 Q rows each -> B_Q=16) x 4 d_slc (128 dims each).
//    SLM = 22 KiB (16 KiB K/V_vnni + 2 KiB K_pe_vnni + 4 KiB S_part).
//    Guaranteed 0 B GRF spill on acm-g10 and bmg-g21.
// ---------------------------------------------------------------------------
sycl::event launch_mla_flash_prefill(sycl::queue& q, const sycl::half* q_abs, const sycl::half* q_b,
                                     const int8_t* c_kv_i8, const sycl::half* c_kv_sc,
                                     const sycl::half* k_pe_f16, sycl::half* o_latent, int m,
                                     int pos_start, int n_heads, int d_nope, float softmax_scale) {
  constexpr int kLocal = 16;
  constexpr int kMQ = 4;
  constexpr int kBQ = 16;
  constexpr int kBN = 16;
  constexpr uint32_t kKvSlmOff = 0u;           // 16 KiB: 16 * 512 * 2B
  constexpr uint32_t kKpeSlmOff = 16384u;      //  2 KiB: 16 * 64 * 2B
  constexpr uint32_t kSPartSlmOff = 18432u;    //  4 KiB: 4 q_grp * 4 d_slc * 4*16 * 4B
  constexpr uint32_t kTotalSlmBytes = 22528u;  // 22 KiB
  const int num_q_blocks = (m + kBQ - 1) / kBQ;
  const int d_qk = d_nope + kRopeDim;

  return q.parallel_for(
      sycl::nd_range<3>(
          sycl::range<3>(static_cast<size_t>(n_heads), static_cast<size_t>(num_q_blocks),
                         static_cast<size_t>(kLocal)),
          sycl::range<3>(1u, 1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int head = static_cast<int>(item.get_group(0));
        const int q_blk = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));

        const int q_grp = lid >> 2;  // 0..3
        const int d_slc = lid & 3;   // 0..3 (128-dim slice of 512)
        const int m_thr = q_blk * kBQ + q_grp * kMQ;
        const int valid_q = (m_thr < m) ? (((m - m_thr) < kMQ) ? (m - m_thr) : kMQ) : 0;
        const int wg_last_m =
            ((q_blk * kBQ + kBQ - 1) < (m - 1)) ? (q_blk * kBQ + kBQ - 1) : (m - 1);
        const int wg_max_kv = pos_start + wg_last_m + 1;

        float m_max[kMQ];
        float l_sum[kMQ];
#pragma unroll
        for (int r = 0; r < kMQ; ++r) {
          m_max[r] = -1e30f;
          l_sum[r] = 0.0f;
        }
        // 16 DPAS output tiles of [4, 8] floats = 64 GRFs (matches esimd_flash_attn.cpp 0B spill)
        esimd::simd<float, kMQ * 8> o_tile[16];
#pragma unroll
        for (int db = 0; db < 16; ++db) {
          o_tile[db] = 0.0f;
        }

        // Cooperative KV-tile thread decomposition:
        // K_vnni: 2 N-blocks (nb=0..1) x 4 jpairs (2 tokens each) x 2 dim-halves (dh=0..1) = 16
        const int k_nb = lid >> 3;           // 0..1
        const int k_jpair = (lid >> 1) & 3;  // 0..3
        const int k_dh = lid & 1;            // 0..1
        // V_vnni: 8 token-pairs (v_p=0..7) x 2 dim-halves (v_dh=0..1) = 16
        const int v_p = lid >> 1;  // 0..7
        const int v_dh = lid & 1;  // 0..1

        const esimd::simd<int32_t, kBN> lanes16(0, 1);
        const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          // Phase 1A: Cooperative load & dequant C_kv[16, 512] -> K_vnni in SLM (16 KiB)
          const int kt0 = kv0 + k_nb * 8 + k_jpair * 2;
          const int kt1 = kt0 + 1;
          for (int g_sub = 0; g_sub < 8; ++g_sub) {
            const int g = k_dh * 8 + g_sub;  // Q8_0_G32 group 0..15 (32 dims)
            esimd::simd<sycl::half, 32> ka32 = 0;
            esimd::simd<sycl::half, 32> kb32 = 0;
            if (kt0 < wg_max_kv) {
              esimd::simd<uint32_t, 8> raw0 = esimd::block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(
                      c_kv_i8 + static_cast<size_t>(kt0) * kKvLoraRank + g * 32),
                  kLoadProps32);
              const float sc0 =
                  static_cast<float>(c_kv_sc[static_cast<size_t>(kt0) * kKvGroups + g]);
              ka32 = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(raw0.bit_cast_view<int8_t>()) * sc0);
            }
            if (kt1 < wg_max_kv) {
              esimd::simd<uint32_t, 8> raw1 = esimd::block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(
                      c_kv_i8 + static_cast<size_t>(kt1) * kKvLoraRank + g * 32),
                  kLoadProps32);
              const float sc1 =
                  static_cast<float>(c_kv_sc[static_cast<size_t>(kt1) * kKvGroups + g]);
              kb32 = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(raw1.bit_cast_view<int8_t>()) * sc1);
            }
#pragma unroll
            for (int half_g = 0; half_g < 2; ++half_g) {
              const int ds = g * 2 + half_g;  // 0..31
              esimd::simd<sycl::half, 16> ka = ka32.select<16, 1>(half_g * 16);
              esimd::simd<sycl::half, 16> kb = kb32.select<16, 1>(half_g * 16);
              esimd::simd<uint32_t, 16> pairs;
              pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
              pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
              const uint32_t blk_base = kKvSlmOff + static_cast<uint32_t>(k_nb * 32 + ds) * 256u;
              esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
            }
          }

          // Phase 1B: Cooperative load K_pe[16, 64] -> K_pe_vnni in SLM (2 KiB)
          if (k_dh == 0) {
            esimd::simd<sycl::half, 64> pa = 0;
            esimd::simd<sycl::half, 64> pb = 0;
            if (kt0 < wg_max_kv) {
              pa = esimd::block_load<sycl::half, 64>(k_pe_f16 + static_cast<size_t>(kt0) * kRopeDim,
                                                     kLoadProps64);
            }
            if (kt1 < wg_max_kv) {
              pb = esimd::block_load<sycl::half, 64>(k_pe_f16 + static_cast<size_t>(kt1) * kRopeDim,
                                                     kLoadProps64);
            }
#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
              esimd::simd<sycl::half, 16> ka = pa.select<16, 1>(ds * 16);
              esimd::simd<sycl::half, 16> kb = pb.select<16, 1>(ds * 16);
              esimd::simd<uint32_t, 16> pairs;
              pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
              pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
              const uint32_t blk_base = kKpeSlmOff + static_cast<uint32_t>(k_nb * 4 + ds) * 256u;
              esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
            }
          }

          esimd::barrier();

          // Phase 2: Partial S[4, 16] over each thread's 128-dim slice via XMX dpas<8, 4>
          esimd::simd<float, kMQ * 8> s0 = 0.0f;
          esimd::simd<float, kMQ * 8> s1 = 0.0f;
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            for (int ds_loc = 0; ds_loc < 8; ++ds_loc) {
              const int ds = d_slc * 8 + ds_loc;
              const int col0 = ds * 16;
              esimd::simd<sycl::half, kMQ * 16> Aa = 0;
#pragma unroll
              for (int r = 0; r < kMQ; ++r) {
                if (r < valid_q) {
                  const size_t q_off =
                      (static_cast<size_t>(m_thr + r) * n_heads + head) * kKvLoraRank + col0;
                  Aa.select<16, 1>(r * 16) =
                      esimd::block_load<sycl::half, 16>(q_abs + q_off, kLoadProps32);
                }
              }
              const esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(ds) * 256u);
              const esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(32 + ds) * 256u);
              s0 = xmx::dpas<8, kMQ, float>(s0, B0, Aa);
              s1 = xmx::dpas<8, kMQ, float>(s1, B1, Aa);
            }
            if (d_slc == 0) {
              for (int ds = 0; ds < 4; ++ds) {
                esimd::simd<sycl::half, kMQ * 16> Aa = 0;
#pragma unroll
                for (int r = 0; r < kMQ; ++r) {
                  if (r < valid_q) {
                    const size_t qp_off =
                        (static_cast<size_t>(m_thr + r) * n_heads + head) * d_qk + d_nope + ds * 16;
                    Aa.select<16, 1>(r * 16) =
                        esimd::block_load<sycl::half, 16>(q_b + qp_off, kLoadProps32);
                  }
                }
                const esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(
                    kKpeSlmOff + static_cast<uint32_t>(ds) * 256u);
                const esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(
                    kKpeSlmOff + static_cast<uint32_t>(4 + ds) * 256u);
                s0 = xmx::dpas<8, kMQ, float>(s0, B0, Aa);
                s1 = xmx::dpas<8, kMQ, float>(s1, B1, Aa);
              }
            }
          }

          const uint32_t my_sp_off = kSPartSlmOff + static_cast<uint32_t>(q_grp * 4 + d_slc) * 256u;
          esimd::slm_block_store<float, 32>(my_sp_off, s0);
          esimd::slm_block_store<float, 32>(my_sp_off + 128u, s1);
          esimd::barrier();

          // Phase 3: Sum 4 d_slc partials + causal online softmax -> P_h[4, 16]
          esimd::simd<sycl::half, kMQ * 16> p_h = 0;
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            const uint32_t grp_sp_base = kSPartSlmOff + static_cast<uint32_t>(q_grp * 4) * 256u;
            esimd::simd<float, 32> sum0 = esimd::slm_block_load<float, 32>(grp_sp_base + 0u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 256u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 512u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 768u);
            esimd::simd<float, 32> sum1 = esimd::slm_block_load<float, 32>(grp_sp_base + 128u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 384u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 640u) +
                                          esimd::slm_block_load<float, 32>(grp_sp_base + 896u);
            sum0 *= softmax_scale;
            sum1 *= softmax_scale;

#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = pos_start + m_thr + r;
              if (r < valid_q && kv0 <= q_pos) {
                esimd::simd<float, kBN> sc;
                sc.select<8, 1>(0) = sum0.select<8, 1>(r * 8);
                sc.select<8, 1>(8) = sum1.select<8, 1>(r * 8);

                const esimd::simd_mask<kBN> invalid = (kv0 + lanes16) > q_pos;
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
                p_h.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p);
              }
            }
          }

          // Wait before overwriting kKvSlmOff with V_vnni
          esimd::barrier();

          // Phase 3B: Pack C_kv[16, 512] into V_vnni in kKvSlmOff (L1-hot c_kv_i8)
          const int vt0 = kv0 + v_p * 2;
          const int vt1 = vt0 + 1;
          for (int g_sub = 0; g_sub < 8; ++g_sub) {
            const int g = v_dh * 8 + g_sub;  // group 0..15 -> 4 db blocks of 8 dims
            esimd::simd<sycl::half, 32> va32 = 0;
            esimd::simd<sycl::half, 32> vb32 = 0;
            if (vt0 < wg_max_kv) {
              esimd::simd<uint32_t, 8> raw0 = esimd::block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(
                      c_kv_i8 + static_cast<size_t>(vt0) * kKvLoraRank + g * 32),
                  kLoadProps32);
              const float sc0 =
                  static_cast<float>(c_kv_sc[static_cast<size_t>(vt0) * kKvGroups + g]);
              va32 = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(raw0.bit_cast_view<int8_t>()) * sc0);
            }
            if (vt1 < wg_max_kv) {
              esimd::simd<uint32_t, 8> raw1 = esimd::block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(
                      c_kv_i8 + static_cast<size_t>(vt1) * kKvLoraRank + g * 32),
                  kLoadProps32);
              const float sc1 =
                  static_cast<float>(c_kv_sc[static_cast<size_t>(vt1) * kKvGroups + g]);
              vb32 = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(raw1.bit_cast_view<int8_t>()) * sc1);
            }
#pragma unroll
            for (int db_sub = 0; db_sub < 4; ++db_sub) {
              const int db_all = g * 4 + db_sub;  // 0..63
              esimd::simd<sycl::half, 16> vpack;
              vpack.select<8, 2>(0) = va32.select<8, 1>(db_sub * 8);
              vpack.select<8, 2>(1) = vb32.select<8, 1>(db_sub * 8);
              esimd::slm_block_store<sycl::half, 16>(kKvSlmOff +
                                                         static_cast<uint32_t>(db_all) * 256u +
                                                         static_cast<uint32_t>(v_p) * 32u,
                                                     vpack);
            }
          }

          esimd::barrier();

          // Phase 4: O_tile[4, 128] += P_h[4, 16] @ V_vnni[16, 128] via 16x dpas<8, 4>
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            const uint32_t slc_base = kKvSlmOff + static_cast<uint32_t>(d_slc * 16) * 256u;
#pragma unroll
            for (int db = 0; db < 16; ++db) {
              const esimd::simd<sycl::half, 128> Bv = esimd::slm_block_load<sycl::half, 128>(
                  slc_base + static_cast<uint32_t>(db) * 256u);
              o_tile[db] = xmx::dpas<8, kMQ, float>(o_tile[db], Bv, p_h);
            }
          }

          esimd::barrier();
        }

        // Final normalize & 256B coalesced store per query row
        if (valid_q > 0) {
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            if (r < valid_q) {
              const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
              esimd::simd<sycl::half, 128> out_h;
#pragma unroll
              for (int db = 0; db < 16; ++db) {
                out_h.select<8, 1>(db * 8) =
                    esimd::simd<sycl::half, 8>(o_tile[db].select<8, 1>(r * 8) * inv_l);
              }
              const size_t dst_off =
                  (static_cast<size_t>(m_thr + r) * n_heads + head) * kKvLoraRank + d_slc * 128;
              esimd::block_store<sycl::half, 128>(o_latent + dst_off, out_h, kStoreProps64);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 7. MLA `noaux_tc` MoE Router (E <= 256, n_group <= 16, top_k <= 16)
// ---------------------------------------------------------------------------
sycl::event launch_mla_router_noaux_tc(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* gate_w, const float* e_bias,
                                       int32_t* out_ids, float* out_wts, int32_t* out_keff, int m,
                                       int hidden, int num_experts, int top_k, int n_group,
                                       int topk_group, int norm_topk_prob,
                                       float routed_scaling_factor) {
  constexpr int kLocal = 32;
  constexpr uint32_t kScoreOff = 0u;      // 1024 B: unbiased sigmoid scores (up to 256 E)
  constexpr uint32_t kChoiceOff = 1024u;  // 1024 B: biased scores for choice
  constexpr uint32_t kGroupOff = 2048u;   //   64 B: group top-2 scores (up to 16 groups)
  constexpr uint32_t kTotalSlmBytes = 2112u;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int tok = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

        for (int e = tid; e < num_experts; e += kLocal) {
          const sycl::half* w_row = gate_w + static_cast<size_t>(e) * hidden;
          float dot = 0.0f;
          for (int k = 0; k < hidden; k += 64) {
            const esimd::simd<float, 64> xv =
                esimd::block_load<sycl::half, 64>(x_row + k, kLoadProps64);
            const esimd::simd<float, 64> wv =
                esimd::block_load<sycl::half, 64>(w_row + k, kLoadStream64);
            dot += esimd::reduce<float>(xv * wv, std::plus<>{});
          }
          const float sig = 1.0f / (1.0f + esimd::exp(-dot));
          const float b = (e_bias != nullptr) ? e_bias[e] : 0.0f;
          esimd::slm_scalar_store<float>(kScoreOff + static_cast<uint32_t>(e) * 4u, sig);
          esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(e) * 4u, sig + b);
        }

        esimd::barrier();

        if (tid == 0) {
          // Group top-2 masking when n_group > 1 && topk_group < n_group (DeepSeek-V3)
          if (n_group > 1 && topk_group < n_group) {
            const int g_size = num_experts / n_group;
            for (int g = 0; g < n_group; ++g) {
              float m1 = -1e30f;
              float m2 = -1e30f;
              const int base = g * g_size;
              for (int j = 0; j < g_size; ++j) {
                const float v = esimd::slm_scalar_load<float>(kChoiceOff +
                                                              static_cast<uint32_t>(base + j) * 4u);
                if (v > m1) {
                  m2 = m1;
                  m1 = v;
                } else if (v > m2) {
                  m2 = v;
                }
              }
              esimd::slm_scalar_store<float>(kGroupOff + static_cast<uint32_t>(g) * 4u, m1 + m2);
            }

            uint32_t keep_mask = 0u;
            for (int k = 0; k < topk_group; ++k) {
              int best_g = 0;
              float best_v = -1e30f;
              for (int g = 0; g < n_group; ++g) {
                if ((keep_mask & (1u << g)) == 0u) {
                  const float gs =
                      esimd::slm_scalar_load<float>(kGroupOff + static_cast<uint32_t>(g) * 4u);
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
                const int base = g * g_size;
                for (int j = 0; j < g_size; ++j) {
                  esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(base + j) * 4u,
                                                 -1e30f);
                }
              }
            }
          }

          const size_t out_base = static_cast<size_t>(tok) * top_k;
          float sum_w = 0.0f;
          for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_v = -1e30f;
            for (int e = 0; e < num_experts; ++e) {
              const float v =
                  esimd::slm_scalar_load<float>(kChoiceOff + static_cast<uint32_t>(e) * 4u);
              if (v > best_v) {
                best_v = v;
                best_e = e;
              }
            }
            esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(best_e) * 4u, -1e30f);
            out_ids[out_base + k] = best_e;
            const float uw =
                esimd::slm_scalar_load<float>(kScoreOff + static_cast<uint32_t>(best_e) * 4u);
            out_wts[out_base + k] = uw;
            sum_w += uw;
          }

          const float scale = (norm_topk_prob != 0) ? (routed_scaling_factor / (sum_w + 1e-20f))
                                                    : routed_scaling_factor;
          for (int k = 0; k < top_k; ++k) {
            out_wts[out_base + k] *= scale;
          }
          if (out_keff != nullptr) {
            out_keff[tok] = top_k;
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 8. Elementwise FP16 SwiGLU (`out = silu(gate) * up`) for Q8 Dense/Shared MLP
// ---------------------------------------------------------------------------
sycl::event launch_mla_silu_mul_f16(sycl::queue& q, const sycl::half* gate, const sycl::half* up,
                                    sycl::half* out, int m, int inter) {
  constexpr int kChunk = 32;
  constexpr int kLocal = 16;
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
        const esimd::simd<float, kChunk> y = (g / (1.0f + esimd::exp(-g))) * u;
        esimd::block_store<sycl::half, kChunk>(out + off, esimd::simd<sycl::half, kChunk>(y),
                                               kStoreProps32);
      });
}

}  // namespace xedeek::kernels
