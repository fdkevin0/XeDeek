#include "kernels/esimd_mxfp4.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

inline constexpr auto kMxWeightProps = xedeek::esimd_lsc::kLoadUncached64;
inline constexpr auto kMxScale32Props = xedeek::esimd_lsc::kLoadStream32;
inline constexpr auto kMxScale16Props = xedeek::esimd_lsc::kLoadCached16;
inline constexpr auto kMxActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kMxStoreProps = xedeek::esimd_lsc::kStoreWb32;

ESIMD_INLINE esimd::simd<sycl::half, 32> decode_e2m1_nib32_to_f16(esimd::simd<uint16_t, 32> nib) {
  esimd::simd<uint16_t, 32> m = nib & uint16_t(0x0007u);
  esimd::simd<uint16_t, 32> mag = (m << 9) + uint16_t(0x3800u);
  esimd::simd<uint16_t, 32> sub_mag = (uint16_t(0u) - m) & uint16_t(0x3800u);
  mag.merge(sub_mag, m < uint16_t(2u));
  esimd::simd<uint16_t, 32> bits = mag | ((nib << 12) & uint16_t(0x8000u));
  return bits.bit_cast_view<sycl::half>();
}

ESIMD_INLINE esimd::simd<float, 16> decode_ue8m0_to_f32(esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint32_t, 16> u = raw;
  esimd::simd<uint32_t, 16> bits = u << 23;
  bits.merge(uint32_t(0x00400000u), u == uint32_t(0u));
  bits.merge(uint32_t(0u), u == uint32_t(0xFFu));
  return bits.bit_cast_view<float>();
}

ESIMD_INLINE esimd::simd<float, 16> mxfp4_half_group_dot16(esimd::simd<uint32_t, 16> w_sub0,
                                                           esimd::simd<uint32_t, 16> w_sub1,
                                                           const esimd::simd<float, 16>& xf) {
  esimd::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
  auto p0_16 = w_sub0.bit_cast_view<uint16_t>();
  auto p1_16 = w_sub1.bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, 32> lo_pair, hi_pair;
  lo_pair.select<16, 1>(0) = p0_16.select<16, 2>(0);
  lo_pair.select<16, 1>(16) = p1_16.select<16, 2>(0);
  hi_pair.select<16, 1>(0) = p0_16.select<16, 2>(1);
  hi_pair.select<16, 1>(16) = p1_16.select<16, 2>(1);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    auto w_lo = decode_e2m1_nib32_to_f16(lo_pair);
    acc0 += esimd::simd<float, 16>(w_lo.select<16, 1>(0)) * static_cast<float>(xf[j]);
    acc1 += esimd::simd<float, 16>(w_lo.select<16, 1>(16)) * static_cast<float>(xf[j + 8]);
    auto w_hi = decode_e2m1_nib32_to_f16(hi_pair);
    acc0 += esimd::simd<float, 16>(w_hi.select<16, 1>(0)) * static_cast<float>(xf[j + 4]);
    acc1 += esimd::simd<float, 16>(w_hi.select<16, 1>(16)) * static_cast<float>(xf[j + 12]);
    if (j < 3) {
      lo_pair >>= 4;
      hi_pair >>= 4;
    }
  }
  return acc0 + acc1;
}

ESIMD_INLINE esimd::simd<float, 16> mxfp4_kblk64_dot16(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                                       esimd::simd<sycl::half, 64>& x_h) {
  auto sc32 = esimd::block_load<uint8_t, 32>(s_ptr, kMxScale32Props);
  esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + g * 64, kMxWeightProps);
    const auto sf = decode_ue8m0_to_f32(sc32.select<16, 1>(g * 16));
    const esimd::simd<float, 16> xf0 = x_h.select<16, 1>(g * 32);
    const esimd::simd<float, 16> xf1 = x_h.select<16, 1>(g * 32 + 16);
    sum += (mxfp4_half_group_dot16(w64.select<16, 1>(0), w64.select<16, 1>(16), xf0) +
            mxfp4_half_group_dot16(w64.select<16, 1>(32), w64.select<16, 1>(48), xf1)) *
           sf;
  }
  return sum;
}

ESIMD_INLINE void unpack_mxfp4_g16_unscaled_to_vnni(esimd::simd<uint32_t, 32> w32,
                                                    esimd::simd<sycl::half, 128>& B0,
                                                    esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    auto p16 = w32.select<16, 1>(half_sub * 16).bit_cast_view<uint16_t>();
    const esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
    const esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
      const int d0 = half_sub * 4 + k2 * 2;
#pragma unroll
      for (int byte = 0; byte < 2; ++byte) {
        const esimd::simd<uint16_t, 16> s_b =
            (byte == 0) ? src : esimd::simd<uint16_t, 16>(src >> 8);
        esimd::simd<uint16_t, 32> nib;
        nib.select<16, 2>(0) = s_b;
        nib.select<16, 2>(1) = s_b >> 4;
        auto pair = decode_e2m1_nib32_to_f16(nib);
        auto p_u32 = pair.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(0);
        B1_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(8);
      }
    }
  }
  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

ESIMD_INLINE esimd::simd<float, 16> apply_gpt_oss_swiglu16(esimd::simd<float, 16> g_sum,
                                                           esimd::simd<float, 16> u_sum,
                                                           float alpha, float limit) {
  if (limit > 0.0f) {
    g_sum = esimd::min(g_sum, limit);
    u_sum = esimd::min(esimd::max(u_sum, -limit), limit);
    const auto ag = esimd::min(esimd::max(g_sum * alpha, -60.0f), 60.0f);
    return (u_sum + 1.0f) * (g_sum / (1.0f + esimd::exp(-ag)));
  }
  const auto gc = esimd::min(esimd::max(g_sum, -60.0f), 60.0f);
  return (g_sum / (1.0f + esimd::exp(-gc))) * u_sum;
}

ESIMD_INLINE void dpas_mxfp4_g32_accum(const uint32_t* w64_ptr, const uint8_t* sc16_ptr,
                                       const esimd::simd<sycl::half, 128>& A0,
                                       const esimd::simd<sycl::half, 128>& A1,
                                       esimd::simd<float, 64>& C0, esimd::simd<float, 64>& C1) {
  auto sf = decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(sc16_ptr, kMxScale16Props));
  const esimd::simd<float, 8> sf0 = sf.select<8, 1>(0), sf1 = sf.select<8, 1>(8);
  esimd::simd<float, 64> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_mxfp4_g16_unscaled_to_vnni(
        esimd::block_load<uint32_t, 32>(w64_ptr + p * 32, kMxWeightProps), B0, B1);
    const auto& A = (p == 0) ? A0 : A1;
    tmp0 = xmx::dpas<8, 8, float>(tmp0, B0, A);
    tmp1 = xmx::dpas<8, 8, float>(tmp1, B1, A);
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    C0.select<8, 1>(r * 8) += tmp0.select<8, 1>(r * 8) * sf0;
    C1.select<8, 1>(r * 8) += tmp1.select<8, 1>(r * 8) * sf1;
  }
}

ESIMD_INLINE void slm_stage_a_8x64(const sycl::half* src_mat, int32_t row_id, int k_dim, int kb,
                                   int a_col_off, int g_base, int a_row_rel) {
  auto a32 = esimd::block_load<sycl::half, 32>(src_mat + static_cast<size_t>(row_id) * k_dim +
                                                   static_cast<size_t>(kb) * Mxfp4G32Spec::kKBlock +
                                                   a_col_off,
                                               kMxActProps);
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32),
                                         a32.select<16, 1>(0));
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32),
                                         a32.select<16, 1>(16));
}

template <bool kIsGateUp>
ESIMD_INLINE void moe_mxfp4_grouped_xmx_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const uint8_t* experts_sc, size_t expert_sc_stride, int num_k_blocks,
    const int32_t* group_in_ids, int group_stride, const int32_t* group_pair_ids,
    const float* group_tok_wts, const sycl::half* experts_bias, size_t expert_bias_stride,
    int k_dim, const sycl::half* x_in, float alpha, float limit, sycl::half* out_mat, int out_dim) {
  constexpr int kTileN = Mxfp4G32Spec::kTileN, kLocal = 16;
  esimd::slm_init<1024u>();
  const int wg_id = static_cast<int>(item.get_group(0));
  const int g = wg_id / wgs_per_group;
  const int wg_in_g = wg_id - g * wgs_per_group;
  const int32_t slot = group_slots[g];
  const int cnt = group_tok_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  const int lid = static_cast<int>(item.get_local_id(0));
  const int nt = wg_in_g * kLocal + lid;
  const bool valid_nt = (nt < num_tiles);
  const int safe_nt = valid_nt ? nt : 0;

  const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
  const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
  const size_t w_kb = static_cast<size_t>(num_k_blocks) * 128u;
  const size_t s_kb = static_cast<size_t>(num_k_blocks) * 32u;
  const size_t w0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * w_kb;
  const size_t s0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * s_kb;
  const size_t w1_base = static_cast<size_t>(2 * safe_nt + 1) * w_kb;
  const size_t s1_base = static_cast<size_t>(2 * safe_nt + 1) * s_kb;

  const int32_t* g_in = group_in_ids + static_cast<size_t>(g) * group_stride;
  const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;
  const float* g_wts =
      kIsGateUp ? nullptr : (group_tok_wts + static_cast<size_t>(g) * group_stride);
  const int a_row_rel = lid / 2, a_col_off = (lid & 1) * 32, g_base = (lid & 1) * 2;

  esimd::simd<float, kTileN> bias0 = 0.0f, bias1 = 0.0f;
  if (valid_nt && experts_bias != nullptr) {
    const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
    if constexpr (kIsGateUp) {
      bias0 = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt) * kTileN,
                                                    kMxActProps);
      bias1 = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt + 1) * kTileN,
                                                    kMxActProps);
    } else {
      bias0 = esimd::block_load<sycl::half, kTileN>(eb + nt * kTileN, kMxActProps);
    }
  }

  for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
    const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
    const int32_t a_row = g_in[(a_row_rel < valid_m) ? (tok_base + a_row_rel) : tok_base];
    esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;

#pragma nounroll
    for (int kb = 0; kb < num_k_blocks; ++kb) {
      slm_stage_a_8x64(x_in, a_row, k_dim, kb, a_col_off, g_base, a_row_rel);
      esimd::barrier();
      if (valid_nt) {
        const size_t kb_w = static_cast<size_t>(kb) * 128u;
        const size_t kb_s = static_cast<size_t>(kb) * 32u;
#pragma nounroll
        for (int grp = 0; grp < 2; ++grp) {
          const auto A0 =
              esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2) * 256u);
          const auto A1 =
              esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2 + 1) * 256u);
          dpas_mxfp4_g32_accum(slot_qw + w0_base + kb_w + grp * 64,
                               slot_sc + s0_base + kb_s + grp * 16, A0, A1, c0_0, c0_1);
          if constexpr (kIsGateUp) {
            dpas_mxfp4_g32_accum(slot_qw + w1_base + kb_w + grp * 64,
                                 slot_sc + s1_base + kb_s + grp * 16, A0, A1, c1_0, c1_1);
          }
        }
      }
      esimd::barrier();
    }
    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        esimd::simd<float, kTileN> v0;
        v0.select<8, 1>(0) = c0_0.select<8, 1>(r * 8);
        v0.select<8, 1>(8) = c0_1.select<8, 1>(r * 8);
        v0 += bias0;
        const int32_t pid = g_pairs[tok_base + r];
        esimd::simd<float, kTileN> out_v;
        if constexpr (kIsGateUp) {
          esimd::simd<float, kTileN> v1;
          v1.select<8, 1>(0) = c1_0.select<8, 1>(r * 8);
          v1.select<8, 1>(8) = c1_1.select<8, 1>(r * 8);
          v1 += bias1;
          out_v = apply_gpt_oss_swiglu16(v0, v1, alpha, limit);
        } else {
          out_v = v0 * g_wts[tok_base + r];
        }
        esimd::block_store<sycl::half, kTileN>(
            out_mat + static_cast<size_t>(pid) * out_dim + nt * kTileN,
            esimd::simd<sycl::half, kTileN>(out_v), kMxStoreProps);
      }
    }
  }
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* active_expert_ids, sycl::half* out_mid,
    int num_active, int inter, int hidden, float alpha, float limit) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Mxfp4G32Spec::kTileN, kBlock = Mxfp4G32Spec::kKBlock;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (SPLIT_K == 2 ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = hidden / kBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
  const size_t expert_bias_stride = static_cast<size_t>(2 * inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float))>();
        }
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / SPLIT_K, s = lid % SPLIT_K;
        const int tile_idx = wg_id * kWgTiles + local_t;
        const bool valid_tile = (tile_idx < total_tiles);
        const int expert_idx = valid_tile ? (tile_idx / num_tiles) : 0;
        const int nt = valid_tile ? (tile_idx % num_tiles) : 0;
        const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;
        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
        if (valid_tile && slot >= 0 && kb_begin < kb_end) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_blocks * 128u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 128u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_blocks * 32u;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 32u;
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            auto x_h = esimd::block_load<sycl::half, 64>(x + static_cast<size_t>(kb) * kBlock,
                                                         kMxActProps);
            gate_acc +=
                mxfp4_kblk64_dot16(slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u,
                                   slot_sc + gate_s_base + static_cast<size_t>(kb) * 32u, x_h);
            up_acc += mxfp4_kblk64_dot16(slot_qw + up_w_base + static_cast<size_t>(kb) * 128u,
                                         slot_sc + up_s_base + static_cast<size_t>(kb) * 32u, x_h);
          }
        }
        if constexpr (SPLIT_K > 1) {
          const uint32_t my_off = static_cast<uint32_t>(lid) * 128u;
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(my_off + 64u, up_acc);
          esimd::barrier();
          if (s != 0) return;
          const uint32_t base_off = static_cast<uint32_t>(local_t * SPLIT_K) * 128u;
#pragma unroll
          for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
            gate_acc +=
                esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(k_s) * 128u);
            up_acc += esimd::slm_block_load<float, kTileN>(base_off +
                                                           static_cast<uint32_t>(k_s) * 128u + 64u);
          }
        }
        if (valid_tile && slot >= 0) {
          if (experts_bias != nullptr) {
            const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
            gate_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                eb + static_cast<size_t>(2 * nt) * kTileN, kMxActProps));
            up_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                eb + static_cast<size_t>(2 * nt + 1) * kTileN, kMxActProps));
          }
          const auto swiglu_v = apply_gpt_oss_swiglu16(gate_acc, up_acc, alpha, limit);
          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
              esimd::simd<sycl::half, kTileN>(swiglu_v), kMxStoreProps);
        }
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Mxfp4G32Spec::kTileN, kBlock = Mxfp4G32Spec::kKBlock;
  constexpr int kExpertThreads = 4, kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? 2 : 1, kLocal = kWgTiles * kThreadsPerTile;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = inter / kBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / kThreadsPerTile, rem = lid % kThreadsPerTile;
        const int e_lane = rem / SPLIT_K, s = rem % SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;
        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> accum = 0.0f;
        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 32u;
          for (int a = e_lane; a < num_active; a += kExpertThreads) {
            const int32_t slot = active_expert_ids[a];
            if (slot < 0) continue;
            const float wt = active_expert_weights[a];
            const sycl::half* xm_a = x_mid + static_cast<size_t>(a) * inter;
            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
            esimd::simd<float, kTileN> e_acc = 0.0f;
            for (int kb = kb_begin; kb < kb_end; ++kb) {
              auto x_h = esimd::block_load<sycl::half, 64>(xm_a + static_cast<size_t>(kb) * kBlock,
                                                           kMxActProps);
              e_acc +=
                  mxfp4_kblk64_dot16(slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u,
                                     slot_sc + tile_s_base + static_cast<size_t>(kb) * 32u, x_h);
            }
            if (s == 0 && experts_bias != nullptr) {
              e_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  experts_bias + static_cast<size_t>(slot) * hidden + nt * kTileN, kMxActProps));
            }
            accum += e_acc * wt;
          }
        }
        esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * 64u, accum);
        esimd::barrier();
        if (rem == 0 && nt < num_n_tiles) {
          const uint32_t base_off = static_cast<uint32_t>(local_nt * kThreadsPerTile) * 64u;
#pragma unroll
          for (int t = 1; t < kThreadsPerTile; ++t) {
            accum +=
                esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) * 64u);
          }
          if (residual_add != nullptr) {
            accum += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kMxActProps));
          }
          esimd::block_store<sycl::half, kTileN>(
              y + nt * kTileN, esimd::simd<sycl::half, kTileN>(accum), kMxStoreProps);
        }
      });
}

inline sycl::event launch_moe_mxfp4_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float alpha, float limit) {
  constexpr int kLocal = 16;
  const int num_tiles = inter / Mxfp4G32Spec::kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = hidden / Mxfp4G32Spec::kKBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
  const size_t expert_bias_stride = static_cast<size_t>(2 * inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_mxfp4_grouped_xmx_body<true>(
                              item, wgs_per_group, group_slots, group_tok_cnt, num_tiles,
                              experts_qw, expert_qw_stride, experts_sc, expert_sc_stride,
                              num_k_blocks, group_tok_ids, group_stride, group_pair_ids, nullptr,
                              experts_bias, expert_bias_stride, hidden, x, alpha, limit, out_mid,
                              inter);
                        });
}

inline sycl::event launch_moe_mxfp4_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kLocal = 16;
  const int num_n_tiles = hidden / Mxfp4G32Spec::kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = inter / Mxfp4G32Spec::kKBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_mxfp4_grouped_xmx_body<false>(
                              item, wgs_per_group, group_slots, group_tok_cnt, num_n_tiles,
                              experts_qw, expert_qw_stride, experts_sc, expert_sc_stride,
                              num_k_blocks, group_pair_ids, group_stride, group_pair_ids,
                              group_tok_wts, experts_bias, static_cast<size_t>(hidden), inter,
                              x_mid, 0.0f, 0.0f, pair_out_half, hidden);
                        });
}

template <typename Fn>
inline sycl::event dispatch_sk_124(int sk, Fn&& fn) {
  if (sk == 1) return fn(std::integral_constant<int, 1>{});
  if (sk == 2) return fn(std::integral_constant<int, 2>{});
  return fn(std::integral_constant<int, 4>{});
}

}  // namespace

sycl::event launch_moe_mxfp4_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw, const uint8_t* experts_sc,
                                            const sycl::half* experts_bias,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float alpha,
                                            float limit) {
  const int num_k_blocks = hidden / Mxfp4G32Spec::kKBlock;
  const int sk = (num_k_blocks >= 4 && num_active <= 8) ? 4 : (num_k_blocks >= 2 ? 2 : 1);
  return dispatch_sk_124(sk, [&](auto sk_tag) {
    return launch_moe_mxfp4_gate_up_swiglu_impl<decltype(sk_tag)::value>(
        q, x, experts_qw, experts_sc, experts_bias, active_expert_ids, out_mid, num_active, inter,
        hidden, alpha, limit);
  });
}

sycl::event launch_moe_mxfp4_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const uint8_t* experts_sc,
                                        const sycl::half* experts_bias,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add) {
  const int num_k_blocks = inter / Mxfp4G32Spec::kKBlock;
  const int sk = (num_k_blocks >= 4) ? 4 : (num_k_blocks >= 2 ? 2 : 1);
  return dispatch_sk_124(sk, [&](auto sk_tag) {
    return launch_moe_mxfp4_down_accum_impl<decltype(sk_tag)::value>(
        q, x_mid, experts_qw, experts_sc, experts_bias, active_expert_ids, active_expert_weights, y,
        num_active, hidden, inter, residual_add);
  });
}

sycl::event launch_moe_mxfp4_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float alpha, float limit) {
  return launch_moe_mxfp4_gate_up_swiglu_grouped_xmx(
      q, x, experts_qw, experts_sc, experts_bias, group_slots, group_tok_cnt, group_tok_ids,
      group_pair_ids, out_mid, num_groups, group_stride, inter, hidden, alpha, limit);
}

sycl::event launch_moe_mxfp4_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  return launch_moe_mxfp4_down_grouped_xmx_stage1(
      q, x_mid, experts_qw, experts_sc, experts_bias, group_slots, group_tok_cnt, group_pair_ids,
      group_tok_wts, pair_out_half, num_groups, group_stride, hidden, inter);
}

sycl::event launch_gpt_oss_router_topk(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* router_w, const sycl::half* router_bias,
                                       int32_t* out_ids, float* out_wts, int num_experts,
                                       int hidden, int top_k, int m) {
  constexpr int kLocal = 32;
  const int num_c32 = hidden / 32;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<64u * sizeof(float)>();
        const int tok = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

        for (int e = lid; e < num_experts; e += kLocal) {
          const sycl::half* w_row = router_w + static_cast<size_t>(e) * hidden;
          esimd::simd<float, 32> acc = 0.0f;
          for (int c = 0; c < num_c32; ++c) {
            acc += esimd::simd<float, 32>(
                       esimd::block_load<sycl::half, 32>(x_row + c * 32, kMxActProps)) *
                   esimd::simd<float, 32>(
                       esimd::block_load<sycl::half, 32>(w_row + c * 32, kMxActProps));
          }
          float logit = esimd::reduce<float>(acc, std::plus<>{});
          if (router_bias != nullptr) logit += static_cast<float>(router_bias[e]);
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(e) * sizeof(float), logit);
        }
        esimd::barrier();
        if (lid == 0) {
          float logits[64], best_vals[16];
          int32_t best_ids[16];
          for (int e = 0; e < num_experts; ++e) {
            logits[e] = esimd::slm_scalar_load<float>(static_cast<uint32_t>(e) * sizeof(float));
          }
          for (int k = 0; k < top_k; ++k) {
            float mx = -1e30f;
            int idx = 0;
            for (int e = 0; e < num_experts; ++e) {
              if (logits[e] > mx) {
                mx = logits[e];
                idx = e;
              }
            }
            best_ids[k] = idx;
            best_vals[k] = mx;
            logits[idx] = -1e38f;
          }
          const float max_v = best_vals[0];
          float sum_exp = 0.0f;
          for (int k = 0; k < top_k; ++k) {
            best_vals[k] = esimd::exp(best_vals[k] - max_v);
            sum_exp += best_vals[k];
          }
          const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          int32_t* id_dst = out_ids + static_cast<size_t>(tok) * top_k;
          float* wt_dst = out_wts + static_cast<size_t>(tok) * top_k;
          for (int k = 0; k < top_k; ++k) {
            id_dst[k] = best_ids[k];
            wt_dst[k] = best_vals[k] * inv_sum;
          }
        }
      });
}

}  // namespace xedeek::kernels
