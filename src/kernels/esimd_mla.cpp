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
  if constexpr (SINGLE_SPLIT) {
    // Ultra-low-latency 2-threads-per-head SIMT path for short context (kv_len < 128) / verify:
    // ~6.4 us/call at d=1, 2 KiB SLM, 0 B spill on both acm-g10 & bmg-g21.
    constexpr int kStep = 4;
    constexpr uint32_t kSlmBufBytes = 32u * 2u * 4u * sizeof(float);  // 1024 B per buffer
    constexpr uint32_t kTotalSlmBytes = 2u * kSlmBufBytes;            // 2048 B double-buffered
    const int wg_h = (n_heads <= 32) ? n_heads : 32;
    const int local_sz = wg_h * 2;
    const int num_h_wgs = (n_heads + wg_h - 1) / wg_h;
    const int d_qk = d_nope + kRopeDim;

    return q.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(static_cast<size_t>(m * num_h_wgs), static_cast<size_t>(num_splits),
                           static_cast<size_t>(local_sz)),
            sycl::range<3>(1u, 1u, static_cast<size_t>(local_sz))),
        [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kTotalSlmBytes>();
          const int wg_mh = static_cast<int>(item.get_group(0));
          const int tok = wg_mh / num_h_wgs;
          const int h_blk = wg_mh % num_h_wgs;
          const int lid = static_cast<int>(item.get_local_id(2));
          const int h_loc = lid >> 1;
          const int d_half = lid & 1;
          const int h = h_blk * wg_h + h_loc;
          const bool active_h = h < n_heads;
          const int kv_len = pos_start + tok + 1;

          float m_max = -1e30f;
          float l_sum = 0.0f;
          esimd::simd<float, 32> o_acc[8];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            o_acc[g] = 0.0f;
          }

          esimd::simd<sycl::half, 32> q_abs_h[8];
          esimd::simd<sycl::half, kRopeDim> q_pe_h = 0;
          if (active_h) {
            const sycl::half* q_ptr =
                q_abs + (static_cast<size_t>(tok) * n_heads + h) * kKvLoraRank + d_half * 256;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              q_abs_h[g] = esimd::block_load<sycl::half, 32>(q_ptr + g * 32, kLoadProps64);
            }
            if (d_half == 0) {
              q_pe_h = esimd::block_load<sycl::half, kRopeDim>(
                  q_b + (static_cast<size_t>(tok) * n_heads + h) * d_qk + d_nope, kLoadProps64);
            }
          }

          const esimd::simd<int32_t, 4> lanes4(0, 1);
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
                  esimd::simd<uint32_t, 64> raw = esimd::block_load<uint32_t, 64>(
                      reinterpret_cast<const uint32_t*>(
                          c_kv_i8 + static_cast<size_t>(kv) * kKvLoraRank + d_half * 256),
                      kLoadProps64);
                  esimd::simd<sycl::half, 8> sc_h = esimd::block_load<sycl::half, 8>(
                      c_kv_sc + static_cast<size_t>(kv) * kKvGroups + d_half * 8, kLoadProps8);
                  esimd::simd<float, 32> dot_acc = 0.0f;
                  if (d_half == 0) {
                    esimd::simd<sycl::half, kRopeDim> kp_h =
                        esimd::block_load<sycl::half, kRopeDim>(
                            k_pe_f16 + static_cast<size_t>(kv) * kRopeDim, kLoadProps64);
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
              esimd::simd<float, 4> sc4 =
                  (esimd::slm_block_load<float, 4>(buf_off + pair_slm_rel) +
                   esimd::slm_block_load<float, 4>(buf_off + pair_slm_rel + 16u)) *
                  softmax_scale;
              const esimd::simd_mask<4> invalid = (kv0 + lanes4) >= kv_len;
              sc4.merge(-1e30f, invalid);

              const float blk_max = esimd::hmax<float>(sc4);
              const float new_max = (blk_max > m_max) ? blk_max : m_max;
              if (new_max > m_max) {
                const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                  o_acc[g] *= exp_old;
                }
                l_sum *= exp_old;
                m_max = new_max;
              }
              esimd::simd<float, 4> p4 = esimd::exp(sc4 - m_max);
              p4.merge(0.0f, invalid);
              l_sum += esimd::reduce<float>(p4, std::plus<>{});

#pragma nounroll
              for (int t = 0; t < 4; ++t) {
                const int kv = kv0 + t;
                if (kv < kv_len) {
                  const float pt = static_cast<float>(p4[t]);
                  esimd::simd<uint32_t, 64> raw = esimd::block_load<uint32_t, 64>(
                      reinterpret_cast<const uint32_t*>(
                          c_kv_i8 + static_cast<size_t>(kv) * kKvLoraRank + d_half * 256),
                      kLoadProps64);
                  esimd::simd<sycl::half, 8> sc_h = esimd::block_load<sycl::half, 8>(
                      c_kv_sc + static_cast<size_t>(kv) * kKvGroups + d_half * 8, kLoadProps8);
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
            const size_t mh = static_cast<size_t>(tok) * n_heads + h;
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const size_t dst_base = mh * kKvLoraRank + d_half * 256;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              esimd::simd<sycl::half, 64> out64;
              out64.select<32, 1>(0) = esimd::simd<sycl::half, 32>(o_acc[p * 2] * inv_l);
              out64.select<32, 1>(32) = esimd::simd<sycl::half, 32>(o_acc[p * 2 + 1] * inv_l);
              esimd::block_store<sycl::half, 64>(o_latent + dst_base + p * 64, out64,
                                                 kStoreProps64);
            }
          }
        });
  } else {
    // Zero-XMX Cooperative-SLM-FP32 Split-KV FlashDecoding (kBN = 8, kv_len >= 128):
    // - 32 threads cooperatively load 1.0x c_kv_i8[8, 512] and dequant int8->FP32 ONCE into
    //   linear 16 KiB SLM (NO VNNI transpose! NO per-head half->float mov(8) conversions!)
    // - Same linear KV_f32[8, 512] SLM buffer serves BOTH Q@K^T and P@V with pure mad(16) f32!
    // - Avoids XMX SYSTOLIC_MODE pipeline flush (~55 us) and Arc A770 XMX clock throttle!
    // - Guaranteed 0 B GRF spill on both acm-g10 & bmg-g21!
    constexpr int kBN = 8;
    constexpr uint32_t kKvSlmOff = 0u;        // 16384 B: linear KV_f32[8, 512]
    constexpr uint32_t kKpeSlmOff = 16384u;   //  2048 B: linear K_pe_f32[8, 64]
    constexpr uint32_t kPartSlmOff = 18432u;  //  2048 B: 32 heads * 2 d_half * 8 floats
    constexpr uint32_t kTotalSlmBytes = 20480u;

    const int wg_h = (n_heads <= 16) ? 16 : ((n_heads <= 32) ? n_heads : 32);
    const int local_sz = wg_h * 2;  // 40 for H=20, 64 for H=128, 32 for H<=16 (always >= 32!)
    const int num_h_wgs = (n_heads + wg_h - 1) / wg_h;
    const int d_qk = d_nope + kRopeDim;

    return q.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(static_cast<size_t>(m * num_h_wgs), static_cast<size_t>(num_splits),
                           static_cast<size_t>(local_sz)),
            sycl::range<3>(1u, 1u, static_cast<size_t>(local_sz))),
        [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kTotalSlmBytes>();
          const int wg_mh = static_cast<int>(item.get_group(0));
          const int tok = wg_mh / num_h_wgs;
          const int h_blk = wg_mh % num_h_wgs;
          const int sp = static_cast<int>(item.get_group(1));
          const int lid = static_cast<int>(item.get_local_id(2));
          const int h_loc = lid >> 1;
          const int d_half = lid & 1;  // 0: dims 0..255, 1: dims 256..511
          const int h = h_blk * wg_h + h_loc;
          const bool active_h = h < n_heads;

          const int kv_len = pos_start + tok + 1;
          const int total_steps = (kv_len + kBN - 1) / kBN;
          const int steps_per_split = (total_steps + num_splits - 1) / num_splits;
          const int t_begin = sp * steps_per_split * kBN;
          const int t_end_raw = t_begin + steps_per_split * kBN;
          const int t_end = (t_end_raw < kv_len) ? t_end_raw : kv_len;

          // Cooperative loader coordinates for lid < 32: 8 tokens x 4 dim-quads (128 dims each)
          const int ld_t = lid >> 2;  // 0..7
          const int ld_q = lid & 3;   // 0..3 (4 Q8_0_G32 groups = 128 dims)
          const uint32_t ld_kv_slm =
              kKvSlmOff + static_cast<uint32_t>(ld_t * kKvLoraRank + ld_q * 128) * 4u;
          const uint32_t ld_kpe_slm = kKpeSlmOff + static_cast<uint32_t>(ld_t * kRopeDim) * 4u;

          float m_max = -1e30f;
          float l_sum = 0.0f;
          esimd::simd<float, 32> o_acc[8];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            o_acc[g] = 0.0f;
          }

          // Preload q_abs[256] (32 GRFs) and q_pe[64] (8 GRFs on d_half==0) ALREADY IN FP32 ONCE.
          esimd::simd<float, 32> q_abs_f[8];
          esimd::simd<float, 32> q_pe_f0 = 0.0f;
          esimd::simd<float, 32> q_pe_f1 = 0.0f;
          if (active_h && t_begin < t_end) {
            const sycl::half* q_ptr =
                q_abs + (static_cast<size_t>(tok) * n_heads + h) * kKvLoraRank + d_half * 256;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              q_abs_f[g] = esimd::block_load<sycl::half, 32>(q_ptr + g * 32, kLoadProps64);
            }
            if (d_half == 0) {
              esimd::simd<sycl::half, kRopeDim> qp_h = esimd::block_load<sycl::half, kRopeDim>(
                  q_b + (static_cast<size_t>(tok) * n_heads + h) * d_qk + d_nope, kLoadProps64);
              q_pe_f0 = qp_h.select<32, 1>(0);
              q_pe_f1 = qp_h.select<32, 1>(32);
            }
          }

          const esimd::simd<int32_t, kBN> lanes8(0, 1);
          const uint32_t my_part_slm =
              kPartSlmOff + static_cast<uint32_t>(h_loc * 2 + d_half) * 32u;
          const uint32_t pair_part_slm = kPartSlmOff + static_cast<uint32_t>(h_loc * 2) * 32u;
          const uint32_t half_dim_bytes = static_cast<uint32_t>(d_half * 256) * 4u;

          for (int kv0 = t_begin; kv0 < t_end; kv0 += kBN) {
            // Phase 1: 32 threads cooperatively load 1.0x c_kv_i8[8, 512] -> linear FP32 in SLM
            if (lid < 32) {
              const int kv = kv0 + ld_t;
              if (kv < t_end) {
                esimd::simd<uint32_t, 32> raw = esimd::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(
                        c_kv_i8 + static_cast<size_t>(kv) * kKvLoraRank + ld_q * 128),
                    kLoadStream64);
                esimd::simd<float, 4> sc = esimd::block_load<sycl::half, 4>(
                    c_kv_sc + static_cast<size_t>(kv) * kKvGroups + ld_q * 4, kLoadProps8);
                auto bytes = raw.bit_cast_view<int8_t>();
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                  const float sg = static_cast<float>(sc[g]);
                  esimd::simd<float, 32> fv =
                      esimd::simd<float, 32>(bytes.select<32, 1>(g * 32)) * sg;
                  esimd::slm_block_store<float, 32>(ld_kv_slm + static_cast<uint32_t>(g) * 128u,
                                                    fv);
                }
                if (ld_q == 0) {
                  esimd::simd<sycl::half, kRopeDim> kp = esimd::block_load<sycl::half, kRopeDim>(
                      k_pe_f16 + static_cast<size_t>(kv) * kRopeDim, kLoadStream64);
                  esimd::slm_block_store<float, 32>(ld_kpe_slm,
                                                    esimd::simd<float, 32>(kp.select<32, 1>(0)));
                  esimd::slm_block_store<float, 32>(ld_kpe_slm + 128u,
                                                    esimd::simd<float, 32>(kp.select<32, 1>(32)));
                }
              }
            }

            esimd::barrier();

            // Phase 2: Pure FP32 mad(16) Q @ K^T reading linear FP32 from SLM (0 mov conversions!)
            if (active_h) {
#pragma nounroll
              for (int t = 0; t < kBN; ++t) {
                float dot = 0.0f;
                if (kv0 + t < t_end) {
                  esimd::simd<float, 32> acc0 = 0.0f;
                  esimd::simd<float, 32> acc1 = 0.0f;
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
                    const esimd::simd<float, 32> k0 = esimd::slm_block_load<float, 32>(off);
                    const esimd::simd<float, 32> k1 = esimd::slm_block_load<float, 32>(off + 128u);
                    acc0 += q_abs_f[p * 2] * k0;
                    acc1 += q_abs_f[p * 2 + 1] * k1;
                  }
                  dot = esimd::reduce<float>(acc0 + acc1, std::plus<>{});
                }
                esimd::slm_scalar_store<float>(my_part_slm + static_cast<uint32_t>(t) * 4u, dot);
              }
            }

            esimd::barrier();

            // Phase 3: Online softmax + pure FP32 mad(16) P @ V reading SAME linear FP32 SLM!
            if (active_h) {
              esimd::simd<float, kBN> sc8 =
                  (esimd::slm_block_load<float, kBN>(pair_part_slm) +
                   esimd::slm_block_load<float, kBN>(pair_part_slm + 32u)) *
                  softmax_scale;
              const esimd::simd_mask<kBN> invalid = (kv0 + lanes8) >= t_end;
              sc8.merge(-1e30f, invalid);

              const float blk_max = esimd::hmax<float>(sc8);
              const float new_max = (blk_max > m_max) ? blk_max : m_max;
              if (new_max > m_max) {
                const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                  o_acc[g] *= exp_old;
                }
                l_sum *= exp_old;
                m_max = new_max;
              }
              esimd::simd<float, kBN> p8 = esimd::exp(sc8 - m_max);
              p8.merge(0.0f, invalid);
              l_sum += esimd::reduce<float>(p8, std::plus<>{});

#pragma nounroll
              for (int t = 0; t < kBN; ++t) {
                if (kv0 + t < t_end) {
                  const float pt = static_cast<float>(p8[t]);
                  const uint32_t row_off =
                      kKvSlmOff + static_cast<uint32_t>(t * kKvLoraRank) * 4u + half_dim_bytes;
#pragma unroll
                  for (int g = 0; g < 8; ++g) {
                    const esimd::simd<float, 32> vf =
                        esimd::slm_block_load<float, 32>(row_off + static_cast<uint32_t>(g) * 128u);
                    o_acc[g] += vf * pt;
                  }
                }
              }
            }

            esimd::barrier();
          }

          // Write FP32 split partials (unconditionally finite 0.0f for empty splits)
          if (active_h) {
            const size_t mhs = (static_cast<size_t>(tok) * n_heads + h) * num_splits + sp;
            float* dst = part_o + mhs * kKvLoraRank + d_half * 256;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              esimd::block_store<float, 32>(dst + g * 32, o_acc[g], kStoreProps64);
            }
            if (d_half == 0) {
              part_m[mhs] = m_max;
              part_l[mhs] = l_sum;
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
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr int kNumKGroups = kKvLoraRank / kGroup;  // 4
  constexpr int kLocalV = 4;                         // 4 v_tiles per WG
  constexpr int kLocal = kLocalV * kNumKGroups;      // 16 threads/WG (4 v_tiles x 4 k_groups)
  // 4 tokens * 4 v_tiles * 4 k_groups * 16 floats * 4B = 4096 B SLM
  constexpr uint32_t kSlmBytes = 4096u;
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
        esimd::slm_init<kSlmBytes>();
        const int m_blk = static_cast<int>(item.get_group(0));
        const int head = static_cast<int>(item.get_group(1));
        const int v_wg = static_cast<int>(item.get_group(2));
        const int lid = static_cast<int>(item.get_local_id(2));
        const int vt_loc = lid >> 2;  // 0..3
        const int kg = lid & 3;       // 0..3
        const int v_tile = v_wg * kLocalV + vt_loc;

        const int m0 = m_blk * 4;
        const int bm_cnt = ((m - m0) < 4) ? (m - m0) : 4;

        esimd::simd<float, kTileN> acc[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[b] = 0.0f;

        if (v_tile < num_v_tiles) {
          const int global_nt = head * head_tile_stride + v_tile_offset + v_tile;
          const size_t tile_s_base = static_cast<size_t>(global_nt) * kNumKGroups * kTileN;
          const esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
              kv_b_sc + tile_s_base + kg * kTileN, kLoadStream32);

          if (bm_cnt == 1) {
            // Decode M=1 fast path: pre-convert 128 FP16 activations -> FP32 once in GRF,
            // zero inner-loop branch or half->float conversion.
            const size_t x_off =
                (static_cast<size_t>(m0) * n_heads + head) * kKvLoraRank + kg * kGroup;
            const esimd::simd<float, kGroup> xf =
                esimd::block_load<sycl::half, kGroup>(o_latent + x_off, kLoadProps64);
            if constexpr (IS_Q8) {
              const size_t tile_w_base = static_cast<size_t>(global_nt) * kNumKGroups * 512u;
              const uint32_t* w_ptr = kv_b_qw + tile_w_base + static_cast<size_t>(kg) * 512u;
              for (int chunk = 0; chunk < 8; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kLoadStream64);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<int32_t, 16> p = w64.select<16, 1>(sub * 16).bit_cast_view<int32_t>();
                  const esimd::simd<float, 16> w0 = (p << 24) >> 24;
                  const esimd::simd<float, 16> w1 = (p << 16) >> 24;
                  const esimd::simd<float, 16> w2 = (p << 8) >> 24;
                  const esimd::simd<float, 16> w3 = p >> 24;
                  const int k_loc = chunk * 16 + sub * 4;
                  acc[0] += w0 * static_cast<float>(xf[k_loc + 0]) +
                            w1 * static_cast<float>(xf[k_loc + 1]) +
                            w2 * static_cast<float>(xf[k_loc + 2]) +
                            w3 * static_cast<float>(xf[k_loc + 3]);
                }
              }
            } else {
              const size_t tile_w_base = static_cast<size_t>(global_nt) * kNumKGroups * 256u;
              const uint32_t* w_ptr = kv_b_qw + tile_w_base + static_cast<size_t>(kg) * 256u;
              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kLoadStream64);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  const esimd::simd<uint32_t, 16> pk = w64.select<16, 1>(sub * 16);
                  const int k_loc = chunk * 32 + sub * 8;
#pragma unroll
                  for (int j = 0; j < 8; ++j) {
                    const esimd::simd<int32_t, 16> nib =
                        esimd::simd<int32_t, 16>((pk >> static_cast<uint32_t>(j * 4)) & 0xFu) - 8;
                    acc[0] += esimd::simd<float, 16>(nib) * static_cast<float>(xf[k_loc + j]);
                  }
                }
              }
            }
            acc[0] *= sc;
          } else {
            // Prefill/batch M=2..4 path: 4-token weight reuse.
            esimd::simd<sycl::half, kGroup> xh[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (b < bm_cnt) {
                const size_t x_off =
                    (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank + kg * kGroup;
                xh[b] = esimd::block_load<sycl::half, kGroup>(o_latent + x_off, kLoadProps64);
              } else {
                xh[b] = 0;
              }
            }

            if constexpr (IS_Q8) {
              const size_t tile_w_base = static_cast<size_t>(global_nt) * kNumKGroups * 512u;
              const uint32_t* w_ptr = kv_b_qw + tile_w_base + static_cast<size_t>(kg) * 512u;
              for (int sub = 0; sub < 32; ++sub) {
                esimd::simd<uint32_t, 16> pk =
                    esimd::block_load<uint32_t, 16>(w_ptr + sub * 16, kLoadStream64);
                auto bytes = pk.bit_cast_view<int8_t>();
                const esimd::simd<float, 16> w0 = bytes.select<16, 4>(0);
                const esimd::simd<float, 16> w1 = bytes.select<16, 4>(1);
                const esimd::simd<float, 16> w2 = bytes.select<16, 4>(2);
                const esimd::simd<float, 16> w3 = bytes.select<16, 4>(3);
                const int k_loc = sub * 4;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                  if (b < bm_cnt) {
                    const float x0 = static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 0]));
                    const float x1 = static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 1]));
                    const float x2 = static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 2]));
                    const float x3 = static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + 3]));
                    acc[b] += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                  }
                }
              }
            } else {
              const size_t tile_w_base = static_cast<size_t>(global_nt) * kNumKGroups * 256u;
              const uint32_t* w_ptr = kv_b_qw + tile_w_base + static_cast<size_t>(kg) * 256u;
              for (int sub = 0; sub < 16; ++sub) {
                const esimd::simd<uint32_t, 16> pk =
                    esimd::block_load<uint32_t, 16>(w_ptr + sub * 16, kLoadStream64);
                const int k_loc = sub * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const esimd::simd<int32_t, 16> nib =
                      esimd::simd<int32_t, 16>((pk >> static_cast<uint32_t>(j * 4)) & 0xFu) - 8;
                  const esimd::simd<float, 16> wf = nib;
#pragma unroll
                  for (int b = 0; b < 4; ++b) {
                    if (b < bm_cnt) {
                      const float xv =
                          static_cast<float>(static_cast<sycl::half>(xh[b][k_loc + j]));
                      acc[b] += wf * xv;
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

    // 4-way K-group SLM reduction per (b, vt_loc)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if (b < bm_cnt) {
            const uint32_t off =
                static_cast<uint32_t>(((b * kLocalV + vt_loc) * kNumKGroups + kg) * kTileN) * 4u;
            esimd::slm_block_store<float, kTileN>(off, acc[b]);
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
              sum += esimd::slm_block_load<float, kTileN>(base + 64u);
              sum += esimd::slm_block_load<float, kTileN>(base + 128u);
              sum += esimd::slm_block_load<float, kTileN>(base + 192u);
              const size_t dst_off =
                  (static_cast<size_t>(m0 + b) * n_heads + head) * d_v + v_tile * kTileN;
              esimd::block_store<sycl::half, kTileN>(
                  o_h + dst_off, esimd::simd<sycl::half, kTileN>(sum), kStoreProps32);
            }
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
//    Vectorized M=1 fast path: 8 rows/thread (16B coalesced store), single
//    Q FP16->FP32 conversion per group, SIMD accumulation with 1 reduce/row.
// ---------------------------------------------------------------------------
sycl::event launch_mla_absorb_q(sycl::queue& q, const sycl::half* q_b, const int8_t* w_uk_t_q8,
                                const sycl::half* w_uk_t_sc, sycl::half* q_abs, int m, int n_heads,
                                int d_nope) {
  constexpr int kLocal = 16;
  constexpr int kRowsPerThr = 4;
  constexpr int kWgsPerHead = kKvLoraRank / (kLocal * kRowsPerThr);  // 8 (160 WGs for H=20)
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
              const int row = r0 + rr;
              const size_t w_off =
                  (static_cast<size_t>(head) * kKvLoraRank + row) * d_nope + g * 64;
              const size_t s_off = (static_cast<size_t>(head) * kKvLoraRank + row) * num_g + g;
              esimd::simd<uint32_t, 16> w_raw = esimd::block_load<uint32_t, 16>(
                  reinterpret_cast<const uint32_t*>(w_uk_t_q8 + w_off), kLoadStream64);
              const float sc = static_cast<float>(w_uk_t_sc[s_off]);
              v_acc[rr] += qf * (esimd::simd<float, 64>(w_raw.bit_cast_view<int8_t>()) * sc);
            }
          }

          esimd::simd<float, kRowsPerThr> out_f;
#pragma unroll
          for (int rr = 0; rr < kRowsPerThr; ++rr) {
            out_f[rr] = esimd::reduce<float>(v_acc[rr], std::plus<>{});
          }
          const size_t dst_off = (static_cast<size_t>(m0) * n_heads + head) * kKvLoraRank + r0;
          esimd::block_store<sycl::half, kRowsPerThr>(
              q_abs + dst_off, esimd::simd<sycl::half, kRowsPerThr>(out_f), kStoreProps8);
        } else {
          esimd::simd<float, kRowsPerThr> acc[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) acc[b] = 0.0f;

          for (int g = 0; g < num_g; ++g) {
            esimd::simd<float, 64> qf[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (b < bm_cnt) {
                const size_t q_off = (static_cast<size_t>(m0 + b) * n_heads + head) * d_qk + g * 64;
                qf[b] = esimd::block_load<sycl::half, 64>(q_b + q_off, kLoadProps64);
              } else {
                qf[b] = 0.0f;
              }
            }

#pragma unroll
            for (int rr = 0; rr < kRowsPerThr; ++rr) {
              const int row = r0 + rr;
              const size_t w_off =
                  (static_cast<size_t>(head) * kKvLoraRank + row) * d_nope + g * 64;
              const size_t s_off = (static_cast<size_t>(head) * kKvLoraRank + row) * num_g + g;
              esimd::simd<uint32_t, 16> w_raw = esimd::block_load<uint32_t, 16>(
                  reinterpret_cast<const uint32_t*>(w_uk_t_q8 + w_off), kLoadStream64);
              const float sc = static_cast<float>(w_uk_t_sc[s_off]);
              const esimd::simd<float, 64> wf =
                  esimd::simd<float, 64>(w_raw.bit_cast_view<int8_t>()) * sc;
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                if (b < bm_cnt) {
                  acc[b][rr] += esimd::reduce<float>(qf[b] * wf, std::plus<>{});
                }
              }
            }
          }

#pragma unroll
          for (int b = 0; b < 4; ++b) {
            if (b < bm_cnt) {
              const size_t dst_off =
                  (static_cast<size_t>(m0 + b) * n_heads + head) * kKvLoraRank + r0;
              esimd::block_store<sycl::half, kRowsPerThr>(
                  q_abs + dst_off, esimd::simd<sycl::half, kRowsPerThr>(acc[b]), kStoreProps8);
            }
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
//    4 WGs per (m, head) x 8 threads/WG = 32 slices of 16 dims (= 512),
//    vectorized part_m/part_l block loads + SIMD exp/hmax, L1-streaming part_o.
// ---------------------------------------------------------------------------
sycl::event launch_mla_split_reduce(sycl::queue& q, const float* part_o, const float* part_m,
                                    const float* part_l, sycl::half* o_latent, int m, int n_heads,
                                    int num_splits) {
  constexpr int kLocal = 8;
  constexpr int kSlice = 16;
  constexpr int kWgsPerHead = kKvLoraRank / (kLocal * kSlice);  // 4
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
          esimd::simd<float, 64> pl = esimd::block_load<float, 64>(part_l + base_s, kLoadProps64);
          esimd::simd<float, 64> pm = esimd::block_load<float, 64>(part_m + base_s, kLoadProps64);
          const esimd::simd_mask<64> active = pl > 0.0f;
          pm.merge(-1e30f, !active);
          const float g_max = esimd::hmax<float>(pm);
          esimd::simd<float, 64> w = esimd::exp(pm - g_max);
          w.merge(0.0f, !active);
          g_sum = esimd::reduce<float>(pl * w, std::plus<>{});
          const float* po_base = part_o + base_s * kKvLoraRank + dim_off;
          for (int sp = 0; sp < 64; sp += 4) {
            const esimd::simd<float, kSlice> p0 =
                esimd::block_load<float, kSlice>(po_base + (sp + 0) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p1 =
                esimd::block_load<float, kSlice>(po_base + (sp + 1) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p2 =
                esimd::block_load<float, kSlice>(po_base + (sp + 2) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p3 =
                esimd::block_load<float, kSlice>(po_base + (sp + 3) * kKvLoraRank, kLoadStream64);
            g_o += p0 * static_cast<float>(w[sp + 0]) + p1 * static_cast<float>(w[sp + 1]) +
                   p2 * static_cast<float>(w[sp + 2]) + p3 * static_cast<float>(w[sp + 3]);
          }
        } else if (num_splits == 32) {
          esimd::simd<float, 32> pl = esimd::block_load<float, 32>(part_l + base_s, kLoadProps32);
          esimd::simd<float, 32> pm = esimd::block_load<float, 32>(part_m + base_s, kLoadProps32);
          const esimd::simd_mask<32> active = pl > 0.0f;
          pm.merge(-1e30f, !active);
          const float g_max = esimd::hmax<float>(pm);
          esimd::simd<float, 32> w = esimd::exp(pm - g_max);
          w.merge(0.0f, !active);
          g_sum = esimd::reduce<float>(pl * w, std::plus<>{});
          const float* po_base = part_o + base_s * kKvLoraRank + dim_off;
          for (int sp = 0; sp < 32; sp += 4) {
            const esimd::simd<float, kSlice> p0 =
                esimd::block_load<float, kSlice>(po_base + (sp + 0) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p1 =
                esimd::block_load<float, kSlice>(po_base + (sp + 1) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p2 =
                esimd::block_load<float, kSlice>(po_base + (sp + 2) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p3 =
                esimd::block_load<float, kSlice>(po_base + (sp + 3) * kKvLoraRank, kLoadStream64);
            g_o += p0 * static_cast<float>(w[sp + 0]) + p1 * static_cast<float>(w[sp + 1]) +
                   p2 * static_cast<float>(w[sp + 2]) + p3 * static_cast<float>(w[sp + 3]);
          }
        } else if (num_splits == 16) {
          esimd::simd<float, 16> pl = esimd::block_load<float, 16>(part_l + base_s, kLoadProps32);
          esimd::simd<float, 16> pm = esimd::block_load<float, 16>(part_m + base_s, kLoadProps32);
          const esimd::simd_mask<16> active = pl > 0.0f;
          pm.merge(-1e30f, !active);
          const float g_max = esimd::hmax<float>(pm);
          esimd::simd<float, 16> w = esimd::exp(pm - g_max);
          w.merge(0.0f, !active);
          g_sum = esimd::reduce<float>(pl * w, std::plus<>{});
          const float* po_base = part_o + base_s * kKvLoraRank + dim_off;
          for (int sp = 0; sp < 16; sp += 4) {
            const esimd::simd<float, kSlice> p0 =
                esimd::block_load<float, kSlice>(po_base + (sp + 0) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p1 =
                esimd::block_load<float, kSlice>(po_base + (sp + 1) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p2 =
                esimd::block_load<float, kSlice>(po_base + (sp + 2) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p3 =
                esimd::block_load<float, kSlice>(po_base + (sp + 3) * kKvLoraRank, kLoadStream64);
            g_o += p0 * static_cast<float>(w[sp + 0]) + p1 * static_cast<float>(w[sp + 1]) +
                   p2 * static_cast<float>(w[sp + 2]) + p3 * static_cast<float>(w[sp + 3]);
          }
        } else if (num_splits == 8) {
          esimd::simd<float, 8> pl = esimd::block_load<float, 8>(part_l + base_s, kLoadProps32);
          esimd::simd<float, 8> pm = esimd::block_load<float, 8>(part_m + base_s, kLoadProps32);
          const esimd::simd_mask<8> active = pl > 0.0f;
          pm.merge(-1e30f, !active);
          const float g_max = esimd::hmax<float>(pm);
          esimd::simd<float, 8> w = esimd::exp(pm - g_max);
          w.merge(0.0f, !active);
          g_sum = esimd::reduce<float>(pl * w, std::plus<>{});
          const float* po_base = part_o + base_s * kKvLoraRank + dim_off;
          for (int sp = 0; sp < 8; sp += 4) {
            const esimd::simd<float, kSlice> p0 =
                esimd::block_load<float, kSlice>(po_base + (sp + 0) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p1 =
                esimd::block_load<float, kSlice>(po_base + (sp + 1) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p2 =
                esimd::block_load<float, kSlice>(po_base + (sp + 2) * kKvLoraRank, kLoadStream64);
            const esimd::simd<float, kSlice> p3 =
                esimd::block_load<float, kSlice>(po_base + (sp + 3) * kKvLoraRank, kLoadStream64);
            g_o += p0 * static_cast<float>(w[sp + 0]) + p1 * static_cast<float>(w[sp + 1]) +
                   p2 * static_cast<float>(w[sp + 2]) + p3 * static_cast<float>(w[sp + 3]);
          }
        } else {
          float g_max = -1e30f;
          for (int sp = 0; sp < num_splits; ++sp) {
            const float ls = part_l[base_s + sp];
            if (ls > 0.0f) {
              const float ms = part_m[base_s + sp];
              if (ms > g_max) g_max = ms;
            }
          }
          for (int sp = 0; sp < num_splits; ++sp) {
            const float ls = part_l[base_s + sp];
            if (ls > 0.0f) {
              const float w = esimd::exp(part_m[base_s + sp] - g_max);
              g_sum += ls * w;
              const esimd::simd<float, kSlice> po = esimd::block_load<float, kSlice>(
                  part_o + (base_s + sp) * kKvLoraRank + dim_off, kLoadStream64);
              g_o += po * w;
            }
          }
        }

        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        esimd::block_store<sycl::half, kSlice>(
            o_latent + static_cast<size_t>(mh) * kKvLoraRank + dim_off,
            esimd::simd<sycl::half, kSlice>(g_o * inv), kStoreProps32);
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
                  kLoadStream32);
              const float sc0 =
                  static_cast<float>(c_kv_sc[static_cast<size_t>(kt0) * kKvGroups + g]);
              ka32 = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(raw0.bit_cast_view<int8_t>()) * sc0);
            }
            if (kt1 < wg_max_kv) {
              esimd::simd<uint32_t, 8> raw1 = esimd::block_load<uint32_t, 8>(
                  reinterpret_cast<const uint32_t*>(
                      c_kv_i8 + static_cast<size_t>(kt1) * kKvLoraRank + g * 32),
                  kLoadStream32);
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
                                                     kLoadStream64);
            }
            if (kt1 < wg_max_kv) {
              pb = esimd::block_load<sycl::half, 64>(k_pe_f16 + static_cast<size_t>(kt1) * kRopeDim,
                                                     kLoadStream64);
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
//    Vectorized dot-product accumulation (single reduce/expert) + register-only
//    SIMD hmax/hmin top-k selection (zero serial SLM scan, exact lowest-ID ties).
// ---------------------------------------------------------------------------
sycl::event launch_mla_router_noaux_tc(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* gate_w, const float* e_bias,
                                       int32_t* out_ids, float* out_wts, int32_t* out_keff, int m,
                                       int hidden, int num_experts, int top_k, int n_group,
                                       int topk_group, int norm_topk_prob,
                                       float routed_scaling_factor) {
  constexpr int kLocal = 64;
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

        // Pre-fill tail sentinel in SLM so 64-wide SIMD hmax never sees uninitialized lanes.
        if (tid >= num_experts) {
          esimd::slm_scalar_store<float>(kScoreOff + static_cast<uint32_t>(tid) * 4u, 0.0f);
          esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(tid) * 4u, -1e30f);
        }

        for (int e = tid; e < num_experts; e += kLocal) {
          const sycl::half* w_row = gate_w + static_cast<size_t>(e) * hidden;
          esimd::simd<float, 64> acc0 = 0.0f;
          esimd::simd<float, 64> acc1 = 0.0f;
          int k = 0;
          for (; k + 128 <= hidden; k += 128) {
            const esimd::simd<float, 64> x0 =
                esimd::block_load<sycl::half, 64>(x_row + k, kLoadProps64);
            const esimd::simd<float, 64> x1 =
                esimd::block_load<sycl::half, 64>(x_row + k + 64, kLoadProps64);
            const esimd::simd<float, 64> w0 =
                esimd::block_load<sycl::half, 64>(w_row + k, kLoadStream64);
            const esimd::simd<float, 64> w1 =
                esimd::block_load<sycl::half, 64>(w_row + k + 64, kLoadStream64);
            acc0 += x0 * w0;
            acc1 += x1 * w1;
          }
          for (; k < hidden; k += 64) {
            const esimd::simd<float, 64> x0 =
                esimd::block_load<sycl::half, 64>(x_row + k, kLoadProps64);
            const esimd::simd<float, 64> w0 =
                esimd::block_load<sycl::half, 64>(w_row + k, kLoadStream64);
            acc0 += x0 * w0;
          }
          const float dot = esimd::reduce<float>(acc0 + acc1, std::plus<>{});
          const float sig = 1.0f / (1.0f + esimd::exp(-dot));
          const float b = (e_bias != nullptr) ? e_bias[e] : 0.0f;
          esimd::slm_scalar_store<float>(kScoreOff + static_cast<uint32_t>(e) * 4u, sig);
          esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(e) * 4u, sig + b);
        }

        esimd::barrier();

        if (tid == 0) {
          const size_t out_base = static_cast<size_t>(tok) * top_k;
          int32_t ids_buf[16];
          float wts_buf[16];
          float sum_w = 0.0f;

          if (num_experts <= 64 && !(n_group > 1 && topk_group < n_group)) {
            esimd::simd<float, 64> ch = esimd::slm_block_load<float, 64>(kChoiceOff);
            esimd::simd<float, 64> sc = esimd::slm_block_load<float, 64>(kScoreOff);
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
          } else {
            // General path (DeepSeek-V3 E <= 256 and/or group top-2 masking)
            if (n_group > 1 && topk_group < n_group) {
              const int g_size = num_experts / n_group;
              for (int g = 0; g < n_group; ++g) {
                float m1 = -1e30f;
                float m2 = -1e30f;
                const int base = g * g_size;
                for (int j = 0; j < g_size; ++j) {
                  const float v = esimd::slm_scalar_load<float>(
                      kChoiceOff + static_cast<uint32_t>(base + j) * 4u);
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
                    esimd::slm_scalar_store<float>(
                        kChoiceOff + static_cast<uint32_t>(base + j) * 4u, -1e30f);
                  }
                }
              }
            }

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
              esimd::slm_scalar_store<float>(kChoiceOff + static_cast<uint32_t>(best_e) * 4u,
                                             -1e30f);
              ids_buf[k] = best_e;
              const float uw =
                  esimd::slm_scalar_load<float>(kScoreOff + static_cast<uint32_t>(best_e) * 4u);
              wts_buf[k] = uw;
              sum_w += uw;
            }
          }

          const float scale = (norm_topk_prob != 0) ? (routed_scaling_factor / (sum_w + 1e-20f))
                                                    : routed_scaling_factor;
          for (int k = 0; k < top_k; ++k) {
            out_ids[out_base + k] = ids_buf[k];
            out_wts[out_base + k] = wts_buf[k] * scale;
          }
          if (out_keff != nullptr) {
            out_keff[tok] = top_k;
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 7b. Multi-WG M=1 MLA Router Stage 1 + Stage 2 (all 32 Xe-cores active!)
//     Stage 1: E WGs x 16 threads (16-way K-split across hidden) -> logits[E]
//     Stage 2: 1 WG x 1 thread reads L2-hot logits[E] -> sigmoid + bias + top-k
// ---------------------------------------------------------------------------
sycl::event launch_mla_router_logits_m1(sycl::queue& q, const sycl::half* x,
                                        const sycl::half* gate_w, float* out_logits, int hidden,
                                        int num_experts) {
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = kLocal * sizeof(float);  // 64 B
  const int k_chunks = hidden / 64;
  const int chunks_per_thr = (k_chunks + kLocal - 1) / kLocal;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(num_experts), static_cast<size_t>(kLocal)),
          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int e = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const int c_begin = tid * chunks_per_thr;
        int c_end = c_begin + chunks_per_thr;
        if (c_end > k_chunks) c_end = k_chunks;

        esimd::simd<float, 64> acc = 0.0f;
        const sycl::half* w_row = gate_w + static_cast<size_t>(e) * hidden;
        for (int c = c_begin; c < c_end; ++c) {
          const int k = c * 64;
          const esimd::simd<float, 64> xv = esimd::block_load<sycl::half, 64>(x + k, kLoadProps64);
          const esimd::simd<float, 64> wv =
              esimd::block_load<sycl::half, 64>(w_row + k, kLoadStream64);
          acc += xv * wv;
        }
        const float partial = esimd::reduce<float>(acc, std::plus<>{});
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u, partial);
        esimd::barrier();
        if (tid == 0) {
          out_logits[e] =
              esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{});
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
                          float wts_buf[16];
                          float sum_w = 0.0f;

                          if (num_experts <= 64 && !(n_group > 1 && topk_group < n_group)) {
                            esimd::simd<float, 64> raw_l = 0.0f;
                            esimd::simd<float, 64> bias_v = 0.0f;
                            if (num_experts == 64) {
                              raw_l = esimd::block_load<float, 64>(logits, kLoadProps64);
                              if (e_bias != nullptr) {
                                bias_v = esimd::block_load<float, 64>(e_bias, kLoadProps64);
                              }
                            } else {
                              for (int e = 0; e < num_experts; ++e) {
                                raw_l[e] = logits[e];
                                bias_v[e] = (e_bias != nullptr) ? e_bias[e] : 0.0f;
                              }
                            }
                            const esimd::simd<int32_t, 64> idx64(0, 1);
                            const esimd::simd_mask<64> invalid = idx64 >= num_experts;
                            esimd::simd<float, 64> sc = 1.0f / (1.0f + esimd::exp(-raw_l));
                            esimd::simd<float, 64> ch = sc + bias_v;
                            ch.merge(-1e30f, invalid);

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
                          } else {
                            float sc_arr[256];
                            float ch_arr[256];
                            for (int e = 0; e < num_experts; ++e) {
                              const float s = 1.0f / (1.0f + esimd::exp(-logits[e]));
                              const float b = (e_bias != nullptr) ? e_bias[e] : 0.0f;
                              sc_arr[e] = s;
                              ch_arr[e] = s + b;
                            }
                            if (n_group > 1 && topk_group < n_group) {
                              const int g_size = num_experts / n_group;
                              float g_scores[16];
                              for (int g = 0; g < n_group; ++g) {
                                float m1 = -1e30f;
                                float m2 = -1e30f;
                                const int base = g * g_size;
                                for (int j = 0; j < g_size; ++j) {
                                  const float v = ch_arr[base + j];
                                  if (v > m1) {
                                    m2 = m1;
                                    m1 = v;
                                  } else if (v > m2) {
                                    m2 = v;
                                  }
                                }
                                g_scores[g] = m1 + m2;
                              }
                              uint32_t keep_mask = 0u;
                              for (int k = 0; k < topk_group; ++k) {
                                int best_g = 0;
                                float best_v = -1e30f;
                                for (int g = 0; g < n_group; ++g) {
                                  if ((keep_mask & (1u << g)) == 0u && g_scores[g] > best_v) {
                                    best_v = g_scores[g];
                                    best_g = g;
                                  }
                                }
                                keep_mask |= (1u << best_g);
                              }
                              for (int g = 0; g < n_group; ++g) {
                                if ((keep_mask & (1u << g)) == 0u) {
                                  const int base = g * g_size;
                                  for (int j = 0; j < g_size; ++j) {
                                    ch_arr[base + j] = -1e30f;
                                  }
                                }
                              }
                            }
                            for (int k = 0; k < top_k; ++k) {
                              int best_e = 0;
                              float best_v = -1e30f;
                              for (int e = 0; e < num_experts; ++e) {
                                if (ch_arr[e] > best_v) {
                                  best_v = ch_arr[e];
                                  best_e = e;
                                }
                              }
                              ch_arr[best_e] = -1e30f;
                              ids_buf[k] = best_e;
                              const float uw = sc_arr[best_e];
                              wts_buf[k] = uw;
                              sum_w += uw;
                            }
                          }

                          const float scale = (norm_topk_prob != 0)
                                                  ? (routed_scaling_factor / (sum_w + 1e-20f))
                                                  : routed_scaling_factor;
                          for (int k = 0; k < top_k; ++k) {
                            out_ids[k] = ids_buf[k];
                            out_wts[k] = wts_buf[k] * scale;
                          }
                          if (out_keff != nullptr) {
                            out_keff[0] = top_k;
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

// ---------------------------------------------------------------------------
// 9. Dequantize Q8_0_G32 `c_kv[kv_start..kv_start+n_tokens, 512]` -> FP16
//    16 threads/WG (1 Q8_0_G32 group = 32 dims/thread), 0 B GRF spill.
// ---------------------------------------------------------------------------
sycl::event launch_mla_dequant_c_kv(sycl::queue& q, const int8_t* c_kv_i8,
                                    const sycl::half* c_kv_sc, sycl::half* out_f16, int kv_start,
                                    int n_tokens) {
  constexpr int kLocal = kKvGroups;  // 16 groups of 32 dims = 512
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tokens), static_cast<size_t>(kLocal)),
                        sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int g = static_cast<int>(item.get_local_id(1));
        const int src_tok = kv_start + tok;
        esimd::simd<uint32_t, 8> raw = esimd::block_load<uint32_t, 8>(
            reinterpret_cast<const uint32_t*>(c_kv_i8 + static_cast<size_t>(src_tok) * kKvLoraRank +
                                              g * 32),
            kLoadStream32);
        const float sc = static_cast<float>(c_kv_sc[static_cast<size_t>(src_tok) * kKvGroups + g]);
        const esimd::simd<sycl::half, 32> out_h =
            esimd::simd<float, 32>(raw.bit_cast_view<int8_t>()) * sc;
        esimd::block_store<sycl::half, 32>(
            out_f16 + static_cast<size_t>(tok) * kKvLoraRank + g * 32, out_h, kStoreProps64);
      });
}

// ---------------------------------------------------------------------------
// 10. Un-Absorbed XMX DPAS Causal FlashPrefill Slab (`<192,256>` & `<128,128>`)
//     Reads `q_b[m, H, d_nope+64]`, `kv_b[slab_len, H, d_nope+d_v]` (from XMX
//     `kv_b_proj`), and `k_pe_f16[kv_slab_start..+slab_len, 64]`.
//     BM=64 queries/WG, BN=16 KV/tile, 128-dim V slice/thread (o_tile[16] = 64 GRFs).
//     Guaranteed 0 B GRF spill on acm-g10 & bmg-g21.
// ---------------------------------------------------------------------------
namespace {

template <int D_NOPE, int D_V>
inline sycl::event launch_mla_unabsorbed_flash_prefill_slab_impl(
    sycl::queue& q, const sycl::half* q_b, const sycl::half* kv_b, const sycl::half* k_pe_f16,
    float* state_o, float* state_m, float* state_l, sycl::half* o_h, int m, int pos_start,
    int kv_slab_start, int slab_len, int n_heads, float softmax_scale, int is_last_slab) {
  static_assert((D_NOPE == 192 && D_V == 256) || (D_NOPE == 128 && D_V == 128),
                "Unabsorbed MLA prefill supports <192,256> (GLM-4.7) and <128,128> (DeepSeek-V3)");
  constexpr int kDQk = D_NOPE + kRopeDim;  // 256 or 192
  constexpr int kDKvb = D_NOPE + D_V;      // 448 or 256
  constexpr int kVHalves = D_V / 128;      // 2 or 1
  constexpr int kMQ = 4;
  constexpr int kBQ = 64;
  constexpr int kQGrps = kBQ / kMQ;          // 16
  constexpr int kLocal = kQGrps * kVHalves;  // 32 or 16
  constexpr int kBN = 16;
  constexpr int kQkSteps = kDQk / 16;  // 16 or 12
  constexpr uint32_t kKSlmOff = 0u;
  constexpr uint32_t kKSlmBytes =
      static_cast<uint32_t>(kBN * kDQk * sizeof(sycl::half));  // 8K / 6K
  constexpr uint32_t kVSlmOff = kKSlmOff + kKSlmBytes;
  constexpr uint32_t kVSlmBytes = static_cast<uint32_t>(kBN * D_V * sizeof(sycl::half));  // 8K / 4K
  constexpr uint32_t kSPartSlmOff = kVSlmOff + kVSlmBytes;
  constexpr uint32_t kSPartSlmBytes =
      (kVHalves > 1) ? static_cast<uint32_t>(kQGrps * kVHalves * kMQ * kBN * sizeof(float)) : 0u;
  constexpr uint32_t kTotalSlmBytes = kSPartSlmOff + kSPartSlmBytes;  // 24 KiB or 10 KiB

  const int num_q_blocks = (m + kBQ - 1) / kBQ;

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

        const int q_grp = (kVHalves > 1) ? (lid >> 1) : lid;
        const int v_half = (kVHalves > 1) ? (lid & 1) : 0;
        const int m_thr = q_blk * kBQ + q_grp * kMQ;
        const int valid_q = (m_thr < m) ? (((m - m_thr) < kMQ) ? (m - m_thr) : kMQ) : 0;
        const int wg_last_m =
            ((q_blk * kBQ + kBQ - 1) < (m - 1)) ? (q_blk * kBQ + kBQ - 1) : (m - 1);
        const int wg_max_q_pos = pos_start + wg_last_m;

        // Fast causal skip for WGs whose queries all precede this KV slab.
        if (wg_max_q_pos < kv_slab_start) {
          if (is_last_slab != 0 && valid_q > 0) {
            for (int r = 0; r < kMQ; ++r) {
              if (r < valid_q) {
                const size_t mh = static_cast<size_t>(m_thr + r) * n_heads + head;
                const float l_r = state_l[mh];
                const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
                const size_t o_off = mh * D_V + static_cast<size_t>(v_half) * 128u;
                esimd::simd<sycl::half, 128> out_h;
                out_h.select<64, 1>(0) = esimd::simd<sycl::half, 64>(
                    esimd::block_load<float, 64>(state_o + o_off, kLoadStream64) * inv_l);
                out_h.select<64, 1>(64) = esimd::simd<sycl::half, 64>(
                    esimd::block_load<float, 64>(state_o + o_off + 64u, kLoadStream64) * inv_l);
                esimd::block_store<sycl::half, 128>(o_h + o_off, out_h, kStoreProps64);
              }
            }
          }
          return;
        }

        float m_max[kMQ];
        float l_sum[kMQ];
        esimd::simd<float, kMQ * 8> o_tile[16];
        if (kv_slab_start == 0) {
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            m_max[r] = -1e30f;
            l_sum[r] = 0.0f;
          }
#pragma unroll
          for (int db = 0; db < 16; ++db) {
            o_tile[db] = 0.0f;
          }
        } else {
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            m_max[r] = -1e30f;
            l_sum[r] = 0.0f;
          }
#pragma unroll
          for (int db = 0; db < 16; ++db) {
            o_tile[db] = 0.0f;
          }
          if (valid_q > 0) {
            for (int r = 0; r < kMQ; ++r) {
              if (r < valid_q) {
                const size_t mh = static_cast<size_t>(m_thr + r) * n_heads + head;
                m_max[r] = state_m[mh];
                l_sum[r] = state_l[mh];
                const size_t o_off = mh * D_V + static_cast<size_t>(v_half) * 128u;
                esimd::simd<float, 64> lo =
                    esimd::block_load<float, 64>(state_o + o_off, kLoadStream64);
                esimd::simd<float, 64> hi =
                    esimd::block_load<float, 64>(state_o + o_off + 64u, kLoadStream64);
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                  o_tile[db].select<8, 1>(r * 8) = lo.select<8, 1>(db * 8);
                  o_tile[8 + db].select<8, 1>(r * 8) = hi.select<8, 1>(db * 8);
                }
              }
            }
          }
        }

        const int wg_eff_slab = ((wg_max_q_pos - kv_slab_start + 1) < slab_len)
                                    ? (wg_max_q_pos - kv_slab_start + 1)
                                    : slab_len;
        const size_t kvb_tok_stride = static_cast<size_t>(n_heads) * kDKvb;
        const size_t kvb_head_off = static_cast<size_t>(head) * kDKvb;
        const esimd::simd<int32_t, kBN> lanes16(0, 1);

        // Cooperative K+V tile thread mapping (8 token pairs x {4 or 2} dim segments).
        const int t_pair = (kVHalves > 1) ? (lid >> 2) : (lid >> 1);  // 0..7
        const int seg = (kVHalves > 1) ? (lid & 3) : (lid & 1);       // 0..3 or 0..1
        const int k_nb = t_pair >> 2;                                 // 0..1
        const int k_jpair = t_pair & 3;                               // 0..3
        const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);

        for (int kv_loc = 0; kv_loc < wg_eff_slab; kv_loc += kBN) {
          const int kv_glob = kv_slab_start + kv_loc;
          const int kt0 = kv_loc + t_pair * 2;
          const int kt1 = kt0 + 1;

          // Phase 1: Cooperative load K[16, D_QK] + V[16, D_V] into separate SLM buffers.
          if constexpr (kVHalves == 2) {
            // GLM-4.7-Flash <192, 256>: 4 segments of 64 dims each for K and V.
            esimd::simd<sycl::half, 64> ka64 = 0;
            esimd::simd<sycl::half, 64> kb64 = 0;
            if (seg < 3) {
              if (kt0 < wg_eff_slab) {
                ka64 = esimd::block_load<sycl::half, 64>(
                    kv_b + static_cast<size_t>(kt0) * kvb_tok_stride + kvb_head_off + seg * 64,
                    kLoadProps64);
              }
              if (kt1 < wg_eff_slab) {
                kb64 = esimd::block_load<sycl::half, 64>(
                    kv_b + static_cast<size_t>(kt1) * kvb_tok_stride + kvb_head_off + seg * 64,
                    kLoadProps64);
              }
            } else {
              if (kt0 < wg_eff_slab) {
                ka64 = esimd::block_load<sycl::half, 64>(
                    k_pe_f16 + static_cast<size_t>(kv_slab_start + kt0) * kRopeDim, kLoadProps64);
              }
              if (kt1 < wg_eff_slab) {
                kb64 = esimd::block_load<sycl::half, 64>(
                    k_pe_f16 + static_cast<size_t>(kv_slab_start + kt1) * kRopeDim, kLoadProps64);
              }
            }
#pragma unroll
            for (int ds_s = 0; ds_s < 4; ++ds_s) {
              const int ds = seg * 4 + ds_s;  // 0..15
              esimd::simd<sycl::half, 16> ka = ka64.select<16, 1>(ds_s * 16);
              esimd::simd<sycl::half, 16> kb = kb64.select<16, 1>(ds_s * 16);
              esimd::simd<uint32_t, 16> pairs;
              pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
              pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
              const uint32_t blk_base =
                  kKSlmOff + static_cast<uint32_t>(k_nb * kQkSteps + ds) * 256u;
              esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
            }

            esimd::simd<sycl::half, 64> va64 = 0;
            esimd::simd<sycl::half, 64> vb64 = 0;
            if (kt0 < wg_eff_slab) {
              va64 = esimd::block_load<sycl::half, 64>(
                  kv_b + static_cast<size_t>(kt0) * kvb_tok_stride + kvb_head_off + D_NOPE +
                      seg * 64,
                  kLoadProps64);
            }
            if (kt1 < wg_eff_slab) {
              vb64 = esimd::block_load<sycl::half, 64>(
                  kv_b + static_cast<size_t>(kt1) * kvb_tok_stride + kvb_head_off + D_NOPE +
                      seg * 64,
                  kLoadProps64);
            }
#pragma unroll
            for (int db_s = 0; db_s < 8; ++db_s) {
              const int db = seg * 8 + db_s;  // 0..31
              esimd::simd<sycl::half, 16> vpack;
              vpack.select<8, 2>(0) = va64.select<8, 1>(db_s * 8);
              vpack.select<8, 2>(1) = vb64.select<8, 1>(db_s * 8);
              esimd::slm_block_store<sycl::half, 16>(
                  kVSlmOff + static_cast<uint32_t>(db) * 256u + static_cast<uint32_t>(t_pair) * 32u,
                  vpack);
            }
          } else {
            // DeepSeek-V3 <128, 128>: seg 0 loads K_nope[0..128]+V[0..64], seg 1 loads K_pe+V[64..128].
            if (seg == 0) {
              for (int k_half = 0; k_half < 2; ++k_half) {
                esimd::simd<sycl::half, 64> ka64 = 0;
                esimd::simd<sycl::half, 64> kb64 = 0;
                if (kt0 < wg_eff_slab) {
                  ka64 = esimd::block_load<sycl::half, 64>(
                      kv_b + static_cast<size_t>(kt0) * kvb_tok_stride + kvb_head_off + k_half * 64,
                      kLoadProps64);
                }
                if (kt1 < wg_eff_slab) {
                  kb64 = esimd::block_load<sycl::half, 64>(
                      kv_b + static_cast<size_t>(kt1) * kvb_tok_stride + kvb_head_off + k_half * 64,
                      kLoadProps64);
                }
#pragma unroll
                for (int ds_s = 0; ds_s < 4; ++ds_s) {
                  const int ds = k_half * 4 + ds_s;  // 0..7
                  esimd::simd<sycl::half, 16> ka = ka64.select<16, 1>(ds_s * 16);
                  esimd::simd<sycl::half, 16> kb = kb64.select<16, 1>(ds_s * 16);
                  esimd::simd<uint32_t, 16> pairs;
                  pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
                  pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
                  const uint32_t blk_base =
                      kKSlmOff + static_cast<uint32_t>(k_nb * kQkSteps + ds) * 256u;
                  esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base,
                                                  pairs.bit_cast_view<uint64_t>());
                }
              }
            } else {
              esimd::simd<sycl::half, 64> pa64 = 0;
              esimd::simd<sycl::half, 64> pb64 = 0;
              if (kt0 < wg_eff_slab) {
                pa64 = esimd::block_load<sycl::half, 64>(
                    k_pe_f16 + static_cast<size_t>(kv_slab_start + kt0) * kRopeDim, kLoadProps64);
              }
              if (kt1 < wg_eff_slab) {
                pb64 = esimd::block_load<sycl::half, 64>(
                    k_pe_f16 + static_cast<size_t>(kv_slab_start + kt1) * kRopeDim, kLoadProps64);
              }
#pragma unroll
              for (int ds_s = 0; ds_s < 4; ++ds_s) {
                const int ds = 8 + ds_s;  // 8..11
                esimd::simd<sycl::half, 16> ka = pa64.select<16, 1>(ds_s * 16);
                esimd::simd<sycl::half, 16> kb = pb64.select<16, 1>(ds_s * 16);
                esimd::simd<uint32_t, 16> pairs;
                pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
                pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
                const uint32_t blk_base =
                    kKSlmOff + static_cast<uint32_t>(k_nb * kQkSteps + ds) * 256u;
                esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
              }
            }

            esimd::simd<sycl::half, 64> va64 = 0;
            esimd::simd<sycl::half, 64> vb64 = 0;
            if (kt0 < wg_eff_slab) {
              va64 = esimd::block_load<sycl::half, 64>(
                  kv_b + static_cast<size_t>(kt0) * kvb_tok_stride + kvb_head_off + D_NOPE +
                      seg * 64,
                  kLoadProps64);
            }
            if (kt1 < wg_eff_slab) {
              vb64 = esimd::block_load<sycl::half, 64>(
                  kv_b + static_cast<size_t>(kt1) * kvb_tok_stride + kvb_head_off + D_NOPE +
                      seg * 64,
                  kLoadProps64);
            }
#pragma unroll
            for (int db_s = 0; db_s < 8; ++db_s) {
              const int db = seg * 8 + db_s;  // 0..15
              esimd::simd<sycl::half, 16> vpack;
              vpack.select<8, 2>(0) = va64.select<8, 1>(db_s * 8);
              vpack.select<8, 2>(1) = vb64.select<8, 1>(db_s * 8);
              esimd::slm_block_store<sycl::half, 16>(
                  kVSlmOff + static_cast<uint32_t>(db) * 256u + static_cast<uint32_t>(t_pair) * 32u,
                  vpack);
            }
          }

          esimd::barrier();

          // Phase 2: S[4, 16] = Q_b * K^T via XMX dpas<8, 4>.
          const bool thr_active = valid_q > 0 && kv_glob <= (pos_start + m_thr + valid_q - 1);
          esimd::simd<float, kMQ * 8> s0 = 0.0f;
          esimd::simd<float, kMQ * 8> s1 = 0.0f;
          if (thr_active) {
            const int ds_begin = (kVHalves > 1) ? (v_half * 8) : 0;
            const int ds_count = (kVHalves > 1) ? 8 : kQkSteps;
            for (int ds_loc = 0; ds_loc < ds_count; ++ds_loc) {
              const int ds = ds_begin + ds_loc;
              const int col0 = ds * 16;
              esimd::simd<sycl::half, kMQ * 16> Aa = 0;
#pragma unroll
              for (int r = 0; r < kMQ; ++r) {
                if (r < valid_q) {
                  const size_t q_off =
                      (static_cast<size_t>(m_thr + r) * n_heads + head) * kDQk + col0;
                  Aa.select<16, 1>(r * 16) =
                      esimd::block_load<sycl::half, 16>(q_b + q_off, kLoadProps32);
                }
              }
              const esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(
                  kKSlmOff + static_cast<uint32_t>(ds) * 256u);
              const esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(
                  kKSlmOff + static_cast<uint32_t>(kQkSteps + ds) * 256u);
              s0 = xmx::dpas<8, kMQ, float>(s0, B0, Aa);
              s1 = xmx::dpas<8, kMQ, float>(s1, B1, Aa);
            }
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

          // Phase 3 + Phase 4: Online softmax + O_tile[4, 128] += P_h @ V_vnni[16, 128].
          if (thr_active) {
            s0 *= softmax_scale;
            s1 *= softmax_scale;
            esimd::simd<sycl::half, kMQ * 16> p_h = 0;
#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = pos_start + m_thr + r;
              if (r < valid_q && kv_glob <= q_pos) {
                esimd::simd<float, kBN> sc;
                sc.select<8, 1>(0) = s0.select<8, 1>(r * 8);
                sc.select<8, 1>(8) = s1.select<8, 1>(r * 8);

                const esimd::simd_mask<kBN> invalid =
                    ((kv_glob + lanes16) > q_pos) | ((kv_loc + lanes16) >= wg_eff_slab);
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

            const uint32_t v_slc_base = kVSlmOff + static_cast<uint32_t>(v_half * 16) * 256u;
#pragma unroll
            for (int db = 0; db < 16; ++db) {
              const esimd::simd<sycl::half, 128> Bv = esimd::slm_block_load<sycl::half, 128>(
                  v_slc_base + static_cast<uint32_t>(db) * 256u);
              o_tile[db] = xmx::dpas<8, kMQ, float>(o_tile[db], Bv, p_h);
            }
          }

          if (kv_loc + kBN < wg_eff_slab) {
            esimd::barrier();
          }
        }

        // Write final normalized FP16 `o_h` on last slab, or spill running FP32 state for next slab.
        if (valid_q > 0) {
          if (is_last_slab != 0) {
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
                const size_t dst_off = (static_cast<size_t>(m_thr + r) * n_heads + head) * D_V +
                                       static_cast<size_t>(v_half) * 128u;
                esimd::block_store<sycl::half, 128>(o_h + dst_off, out_h, kStoreProps64);
              }
            }
          } else {
            for (int r = 0; r < kMQ; ++r) {
              if (r < valid_q) {
                const size_t mh = static_cast<size_t>(m_thr + r) * n_heads + head;
                if (v_half == 0) {
                  state_m[mh] = m_max[r];
                  state_l[mh] = l_sum[r];
                }
                esimd::simd<float, 64> lo;
                esimd::simd<float, 64> hi;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                  lo.select<8, 1>(db * 8) = o_tile[db].select<8, 1>(r * 8);
                  hi.select<8, 1>(db * 8) = o_tile[8 + db].select<8, 1>(r * 8);
                }
                const size_t dst_off = mh * D_V + static_cast<size_t>(v_half) * 128u;
                esimd::block_store<float, 64>(state_o + dst_off, lo, kStoreProps64);
                esimd::block_store<float, 64>(state_o + dst_off + 64u, hi, kStoreProps64);
              }
            }
          }
        }
      });
}

}  // namespace

sycl::event launch_mla_unabsorbed_flash_prefill_slab(
    sycl::queue& q, const sycl::half* q_b, const sycl::half* kv_b, const sycl::half* k_pe_f16,
    float* state_o, float* state_m, float* state_l, sycl::half* o_h, int m, int pos_start,
    int kv_slab_start, int slab_len, int n_heads, int d_nope, int d_v, float softmax_scale,
    int is_last_slab) {
  if (d_nope == 128 && d_v == 128) {
    return launch_mla_unabsorbed_flash_prefill_slab_impl<128, 128>(
        q, q_b, kv_b, k_pe_f16, state_o, state_m, state_l, o_h, m, pos_start, kv_slab_start,
        slab_len, n_heads, softmax_scale, is_last_slab);
  }
  return launch_mla_unabsorbed_flash_prefill_slab_impl<192, 256>(
      q, q_b, kv_b, k_pe_f16, state_o, state_m, state_l, o_h, m, pos_start, kv_slab_start, slab_len,
      n_heads, softmax_scale, is_last_slab);
}

}  // namespace xedeek::kernels
