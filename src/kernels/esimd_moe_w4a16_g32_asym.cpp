#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_gemv.hpp"
#include "kernels/esimd_moe_unpack.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels::moe_slots_v1_abi {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

namespace {

ESIMD_INLINE void dpas8_w4_g32_asym_uncached(const uint32_t* w64_ptr, const sycl::half* sm32_ptr,
                                             esimd::simd<float, 64>& C0,
                                             esimd::simd<float, 64>& C1) {
  esimd_quant::dpas8_w4_g32_asym_slm_a_impl(w64_ptr, sm32_ptr, kWeightUncachedProps, C0, C1);
}

template <bool kIsGateUp, bool kIsRelu2 = false>
ESIMD_INLINE void moe_w4_g32_asym_grouped_xmx_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const sycl::half* experts_sm, size_t expert_sm_stride, int active_kg,
    int padded_kg, const int32_t* group_in_ids, int group_stride, const int32_t* group_pair_ids,
    const float* group_tok_wts, int k_dim, const sycl::half* x_in, float gate_cap, float up_cap,
    sycl::half* out_mat, int out_dim) {
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kLocal = 16;
  esimd::slm_init<512u>();

  int g = 0, cnt = 0, lid = 0, nt = 0, safe_nt = 0;
  int32_t slot = -1;
  bool valid_nt = false;
  if (!moe_detail::grouped_xmx_header<kLocal>(item, wgs_per_group, group_slots, group_tok_cnt,
                                              num_tiles, g, slot, cnt, lid, nt, valid_nt,
                                              safe_nt)) {
    return;
  }

  const uint32_t* slot_qw = moe_detail::expert_plane(experts_qw, slot, expert_qw_stride);
  const sycl::half* slot_sm = moe_detail::expert_plane(experts_sm, slot, expert_sm_stride);

  const size_t w_tile_stride = static_cast<size_t>(padded_kg) * 64u;
  const size_t s_tile_stride = static_cast<size_t>(padded_kg) * 32u;
  const size_t base_tile = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt);

  const int32_t* g_in = group_in_ids + static_cast<size_t>(g) * static_cast<size_t>(group_stride);
  const int32_t* g_pairs =
      group_pair_ids + static_cast<size_t>(g) * static_cast<size_t>(group_stride);
  const float* g_wts =
      (kIsGateUp || kIsRelu2)
          ? nullptr
          : (group_tok_wts + static_cast<size_t>(g) * static_cast<size_t>(group_stride));
  const int row_rel = lid >> 1;
  const int ks_half = lid & 1;

  for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
    const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
    const int32_t a_row = g_in[(row_rel < valid_m) ? (tok_base + row_rel) : tok_base];
    esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;

#pragma nounroll
    for (int kg = 0; kg < active_kg; ++kg) {
      const auto a16 = esimd::block_load<sycl::half, 16>(
          x_in + static_cast<size_t>(a_row) * static_cast<size_t>(k_dim) +
              static_cast<size_t>(kg) * 32u + static_cast<size_t>(ks_half * 16),
          kActProps);
      esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((ks_half * 8 + row_rel) * 32),
                                             a16);
      esimd::barrier();
      if (valid_nt) {
        if constexpr (kIsGateUp) {
#pragma nounroll
          for (int branch = 0; branch < 2; ++branch) {
            const size_t t_idx = base_tile + static_cast<size_t>(branch);
            esimd::simd<float, 64> b0 = (branch == 0) ? c0_0 : c1_0;
            esimd::simd<float, 64> b1 = (branch == 0) ? c0_1 : c1_1;
            dpas8_w4_g32_asym_uncached(
                slot_qw + t_idx * w_tile_stride + static_cast<size_t>(kg) * 64u,
                slot_sm + t_idx * s_tile_stride + static_cast<size_t>(kg) * 32u, b0, b1);
            if (branch == 0) {
              c0_0 = b0;
              c0_1 = b1;
            } else {
              c1_0 = b0;
              c1_1 = b1;
            }
          }
        } else {
          dpas8_w4_g32_asym_uncached(
              slot_qw + base_tile * w_tile_stride + static_cast<size_t>(kg) * 64u,
              slot_sm + base_tile * s_tile_stride + static_cast<size_t>(kg) * 32u, c0_0, c0_1);
        }
      }
      esimd::barrier();
    }

    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        const int32_t out_row = g_pairs[tok_base + r];
        const size_t dst_off = static_cast<size_t>(out_row) * static_cast<size_t>(out_dim) +
                               static_cast<size_t>(nt) * kTileN;
        if constexpr (kIsRelu2) {
          const auto u_row = moe_detail::join_dpas_row16(c0_0, c0_1, r);
          const esimd::simd<sycl::half, kTileN> h_out =
              esimd::simd<sycl::half, kTileN>(moe_detail::clamped_relu2_16(u_row, gate_cap));
          esimd::block_store<sycl::half, kTileN>(out_mat + dst_off, h_out, kStoreProps);
        } else if constexpr (kIsGateUp) {
          const auto g_row = moe_detail::join_dpas_row16(c0_0, c0_1, r);
          const auto u_row = moe_detail::join_dpas_row16(c1_0, c1_1, r);
          const esimd::simd<sycl::half, kTileN> h_out =
              moe_detail::eval_swiglu16(g_row, u_row, gate_cap, up_cap);
          esimd::block_store<sycl::half, kTileN>(out_mat + dst_off, h_out, kStoreProps);
        } else {
          const auto y_row = moe_detail::join_dpas_row16(c0_0, c0_1, r) * g_wts[tok_base + r];
          esimd::block_store<sycl::half, kTileN>(
              out_mat + dst_off, esimd::simd<sycl::half, kTileN>(y_row), kStoreProps);
        }
      }
    }
  }
}

template <int SPLIT_K, bool kIsRelu2>
ESIMD_INLINE void moe_w4a16_g32_asym_m1_gu_body(sycl::nd_item<1> item,
                                                const ::xedeek::MoeM1GateUpParams& p) {
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 32 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlotBytes = (kIsRelu2 ? 1u : 2u) * kTileN * sizeof(float);

  if constexpr (SPLIT_K > 1) {
    esimd::slm_init<static_cast<uint32_t>(kLocal) * kSlotBytes>();
  }
  int lid = 0, local_t = 0, s = 0, linear_tile = 0, kg_begin = 0, kg_end = 0;
  moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, p.num_k_groups, lid, local_t, s,
                                                    linear_tile, kg_begin, kg_end);
  const bool valid_tile = (linear_tile < p.total_tiles);
  const int expert_idx = valid_tile ? (linear_tile / p.num_tiles) : 0;
  const int nt = valid_tile ? (linear_tile - expert_idx * p.num_tiles) : 0;
  const int32_t slot = valid_tile ? p.active_expert_ids[expert_idx] : -1;

  esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
  if (valid_tile && slot >= 0 && kg_begin < kg_end) {
    const uint32_t* slot_qw = moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
    const sycl::half* slot_sm = moe_detail::expert_plane(
        static_cast<const sycl::half*>(p.experts_sc), slot, p.expert_sc_stride);
    const sycl::half* x_ptr = static_cast<const sycl::half*>(p.x);
    if constexpr (kIsRelu2) {
      const size_t p_kg = static_cast<size_t>(p.padded_k_groups);
      const size_t tile_w_base = static_cast<size_t>(nt) * p_kg * 64u;
      const size_t tile_s_base = static_cast<size_t>(nt) * p_kg * 32u;
      for (int kg = kg_begin; kg < kg_end; ++kg) {
        up_acc += w4_g32_asym_kgroup_dot16(x_ptr + static_cast<size_t>(kg) * kGroup,
                                           slot_qw + tile_w_base + static_cast<size_t>(kg) * 64u,
                                           slot_sm + tile_s_base + static_cast<size_t>(kg) * 32u,
                                           kWeightUncachedProps, kScaleProps);
      }
    } else {
      esimd_quant::w4_g32_asym_gate_up_m1_accum(x_ptr, slot_qw, slot_sm, nt,
                                                static_cast<size_t>(p.padded_k_groups), kg_begin,
                                                kg_end, kWeightUncachedProps, gate_acc, up_acc);
    }
  }
  if constexpr (SPLIT_K > 1) {
    const uint32_t my_off = static_cast<uint32_t>(lid) * kSlotBytes;
    if constexpr (kIsRelu2) {
      esimd::slm_block_store<float, kTileN>(my_off, up_acc);
    } else {
      esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
      esimd::slm_block_store<float, kTileN>(my_off + 64u, up_acc);
    }
    esimd::barrier();
    if (s != 0) return;
    const uint32_t base_off = static_cast<uint32_t>(local_t * SPLIT_K) * kSlotBytes;
    if constexpr (kIsRelu2) {
      up_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base_off, kSlotBytes);
    } else {
      gate_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base_off, kSlotBytes);
      up_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base_off + 64u, kSlotBytes);
    }
  }
  if (valid_tile) {
    esimd::simd<sycl::half, kTileN> h_out;
    if constexpr (kIsRelu2) {
      h_out = esimd::simd<sycl::half, kTileN>(moe_detail::clamped_relu2_16(up_acc, p.act_p0));
    } else {
      h_out = moe_detail::eval_swiglu16(gate_acc, up_acc, p.act_p0, p.act_p1);
    }
    esimd::block_store<sycl::half, kTileN>(
        static_cast<sycl::half*>(p.out_mid) +
            static_cast<size_t>(expert_idx) * static_cast<size_t>(p.inter) +
            static_cast<size_t>(nt) * kTileN,
        h_out, kStoreProps);
  }
}

template <bool kIsGateUp, bool kIsRelu2, int SPLIT_K>
ESIMD_INLINE void moe_w4_g32_asym_grouped_verify_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const sycl::half* experts_sm, size_t expert_sm_stride, int active_kg,
    int padded_kg, const int32_t* group_in_ids, int group_stride, const int32_t* group_pair_ids,
    const float* group_tok_wts, int k_dim, const sycl::half* x_in, float gate_cap, float up_cap,
    sycl::half* out_mat, int out_dim) {
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  const size_t w_ts = static_cast<size_t>(padded_kg) * 64u;
  const size_t s_ts = static_cast<size_t>(padded_kg) * 32u;

  auto noop_lut = [](int) XEDEEK_ESIMD_LAMBDA {};

  auto accum_single_gu = [&](int32_t slot, int nt, const sycl::half* x0, int kg_begin, int kg_end,
                             esimd::simd<float, 16>& g_acc,
                             esimd::simd<float, 16>& u_acc) XEDEEK_ESIMD_LAMBDA {
    const uint32_t* slot_qw = moe_detail::expert_plane(experts_qw, slot, expert_qw_stride);
    const sycl::half* slot_sm = moe_detail::expert_plane(experts_sm, slot, expert_sm_stride);
    esimd_quant::w4_g32_asym_gate_up_m1_accum(x0, slot_qw, slot_sm, nt,
                                              static_cast<size_t>(padded_kg), kg_begin, kg_end,
                                              kWeightUncachedProps, g_acc, u_acc);
  };

  auto accum_branch = [&](auto bn_c, int32_t slot, int nt, int branch,
                          const sycl::half* const* x_ptrs, int kg_begin, int kg_end,
                          esimd::simd<float, 16>* acc) XEDEEK_ESIMD_LAMBDA {
    constexpr int kBn = bn_c.value;
    const uint32_t* slot_qw = moe_detail::expert_plane(experts_qw, slot, expert_qw_stride);
    const sycl::half* slot_sm = moe_detail::expert_plane(experts_sm, slot, expert_sm_stride);
    const size_t t_idx = kIsGateUp ? (static_cast<size_t>(2 * nt) + static_cast<size_t>(branch))
                                   : static_cast<size_t>(nt);
    const uint32_t* tw = slot_qw + t_idx * w_ts;
    const sycl::half* ts = slot_sm + t_idx * s_ts;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const size_t k_off = static_cast<size_t>(kg) * kGroup;
      if constexpr (kBn == 1) {
        acc[0] += w4_g32_asym_kgroup_dot16(x_ptrs[0] + k_off, tw + static_cast<size_t>(kg) * 64u,
                                           ts + static_cast<size_t>(kg) * 32u, kWeightUncachedProps,
                                           kScaleProps);
      } else {
        const sycl::half* xp[kBn];
#pragma unroll
        for (int r = 0; r < kBn; ++r) xp[r] = x_ptrs[r] + k_off;
        w4_g32_asym_kgroup_dot16_multi<kBn>(xp, tw + static_cast<size_t>(kg) * 64u,
                                            ts + static_cast<size_t>(kg) * 32u,
                                            kWeightUncachedProps, kScaleProps, acc);
      }
    }
  };

  auto emit_gu = [&](int32_t, int nt, int32_t pair_id, esimd::simd<float, 16> g_sum,
                     esimd::simd<float, 16> u_sum) XEDEEK_ESIMD_LAMBDA {
    const size_t dst_off =
        static_cast<size_t>(pair_id) * static_cast<size_t>(out_dim) + static_cast<size_t>(nt) * 16u;
    esimd::block_store<sycl::half, 16>(
        out_mat + dst_off, moe_detail::eval_swiglu16(g_sum, u_sum, gate_cap, up_cap), kStoreProps);
  };

  auto emit_single = [&](int32_t, int nt, int g, int tok_idx, int32_t pair_id,
                         esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
    const size_t dst_off =
        static_cast<size_t>(pair_id) * static_cast<size_t>(out_dim) + static_cast<size_t>(nt) * 16u;
    esimd::simd<float, 16> out_v;
    if constexpr (kIsRelu2) {
      out_v = moe_detail::clamped_relu2_16(sum, gate_cap);
    } else {
      const float w =
          group_tok_wts[static_cast<size_t>(g) * group_stride + static_cast<size_t>(tok_idx)];
      out_v = sum * w;
    }
    esimd::block_store<sycl::half, 16>(out_mat + dst_off, esimd::simd<sycl::half, 16>(out_v),
                                       kStoreProps);
  };

  moe_detail::moe_grouped_verify_skeleton<SPLIT_K, kIsGateUp, 0u>(
      item, wgs_per_group, group_slots, group_tok_cnt, group_in_ids, group_pair_ids, group_stride,
      num_tiles, active_kg, k_dim, x_in, noop_lut, accum_single_gu, accum_branch, emit_gu,
      emit_single);
}

template <bool kIsRelu2>
ESIMD_INLINE void moe_w4_g32_asym_grouped_gu_dispatch(sycl::nd_item<1> item,
                                                      const ::xedeek::MoeGroupedGateUpParams& p) {
  moe_w4_g32_asym_grouped_xmx_body<!kIsRelu2, kIsRelu2>(
      item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
      p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,
      p.num_k_groups, p.padded_k_groups, p.group_tok_ids, p.group_stride, p.group_pair_ids, nullptr,
      p.hidden, static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,
      static_cast<sycl::half*>(p.out_mid), p.inter);
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. M = 1 Active-Expert Fused Gate + Up + (Softcapped) SwiGLU
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_g32_asym_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sm,
    const int32_t* active_expert_ids, sycl::half* out_mid, int num_active, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 32 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1GateUpParams p{
      x,
      experts_qw,
      experts_sm,
      nullptr,
      nullptr,
      active_expert_ids,
      out_mid,
      W4A16G32AsymSpec::qweight_u32_count(2 * inter, hidden),
      W4A16G32AsymSpec::scale_min_f16_count(2 * inter, hidden),
      0u,
      num_tiles,
      total_tiles,
      hidden / kGroup,
      static_cast<int>(W4A16G32AsymSpec::padded_k_groups(hidden)),
      inter,
      gate_cap,
      up_cap,
      0u,
  };

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_w4a16_g32_asym_m1_gu_body<SPLIT_K, false>(item, p);
                        });
}

// ---------------------------------------------------------------------------
// 2. M = 1 Active-Expert Down-Projection + Weighted SLM Reduction
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_g32_asym_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sm, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1DownAccumParams p{
      x_mid,
      experts_qw,
      experts_sm,
      nullptr,
      nullptr,
      active_expert_ids,
      active_expert_weights,
      residual_add,
      y,
      W4A16G32AsymSpec::qweight_u32_count(hidden, inter),
      W4A16G32AsymSpec::scale_min_f16_count(hidden, inter),
      inter / kGroup,
      static_cast<int>(W4A16G32AsymSpec::padded_k_groups(inter)),
      num_n_tiles,
      num_active,
      hidden,
      inter,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / kThreadsPerTile;
        const int rem = lid - local_nt * kThreadsPerTile;
        const int e_tid = rem / SPLIT_K;
        const int s = rem - e_tid * SPLIT_K;
        const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_nt;
        const int kg_begin = (s * p.num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * p.num_k_groups) / SPLIT_K;

        esimd::simd<float, kTileN> partial = 0.0f;
        if (nt < p.num_n_tiles && kg_begin < kg_end) {
          const size_t p_kg = static_cast<size_t>(p.padded_k_groups);
          const size_t tile_w_base = static_cast<size_t>(nt) * p_kg * 64u;
          const size_t tile_s_base = static_cast<size_t>(nt) * p_kg * 32u;
          const sycl::half* xm_base = static_cast<const sycl::half*>(p.x_mid);
          for (int e_idx = e_tid; e_idx < p.num_active; e_idx += kExpertThreads) {
            const int32_t slot = p.active_expert_ids[e_idx];
            if (slot < 0) continue;
            const float rw = p.active_expert_weights[e_idx];
            const uint32_t* slot_qw =
                moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
            const sycl::half* slot_sm = moe_detail::expert_plane(
                static_cast<const sycl::half*>(p.experts_sc), slot, p.expert_sc_stride);
            const sycl::half* xm_row =
                xm_base + static_cast<size_t>(e_idx) * static_cast<size_t>(p.inter);
            esimd::simd<float, kTileN> e_acc = 0.0f;
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              e_acc +=
                  w4_g32_asym_kgroup_dot16(xm_row + static_cast<size_t>(kg) * kGroup,
                                           slot_qw + tile_w_base + static_cast<size_t>(kg) * 64u,
                                           slot_sm + tile_s_base + static_cast<size_t>(kg) * 32u,
                                           kWeightUncachedProps, kScaleProps);
            }
            partial += e_acc * rw;
          }
        }
        esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * 64u, partial);
        esimd::barrier();
        if (rem != 0 || nt >= p.num_n_tiles) return;

        esimd::simd<float, kTileN> sum = moe_detail::slm_reduce_splitk_vec16<kThreadsPerTile>(
            static_cast<uint32_t>(local_nt * kThreadsPerTile) * 64u, 64u);
        const size_t out_off = static_cast<size_t>(nt) * kTileN;
        if (p.residual_add != nullptr) {
          sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              static_cast<const sycl::half*>(p.residual_add) + out_off, kActProps));
        }
        esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.y) + out_off,
                                               esimd::simd<sycl::half, kTileN>(sum), kStoreProps);
      });
}

// ---------------------------------------------------------------------------
// 3. Grouped Multi-Token XMX DPAS Gate+Up+SwiGLU & Down Stage 1
// ---------------------------------------------------------------------------
inline sycl::event launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sm,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float gate_cap, float up_cap) {
  constexpr int kLocal = 16;
  const int num_tiles = inter / W4A16G32AsymSpec::kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedGateUpParams p{
      x,
      experts_qw,
      experts_sm,
      nullptr,
      nullptr,
      group_slots,
      group_tok_cnt,
      group_tok_ids,
      group_pair_ids,
      out_mid,
      W4A16G32AsymSpec::qweight_u32_count(2 * inter, hidden),
      W4A16G32AsymSpec::scale_min_f16_count(2 * inter, hidden),
      0u,
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_tiles,
      hidden / W4A16G32AsymSpec::kGroupSize,
      static_cast<int>(W4A16G32AsymSpec::padded_k_groups(hidden)),
      inter,
      hidden,
      gate_cap,
      up_cap,
  };

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_w4_g32_asym_grouped_gu_dispatch<false>(item, p);
                        });
}

inline sycl::event launch_moe_w4a16_g32_asym_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sm, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kLocal = 16;
  const int num_n_tiles = hidden / W4A16G32AsymSpec::kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedDownStage1Params p{
      x_mid,
      experts_qw,
      experts_sm,
      nullptr,
      nullptr,
      group_slots,
      group_tok_cnt,
      group_pair_ids,
      group_tok_wts,
      pair_out_half,
      W4A16G32AsymSpec::qweight_u32_count(hidden, inter),
      W4A16G32AsymSpec::scale_min_f16_count(hidden, inter),
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_n_tiles,
      inter / W4A16G32AsymSpec::kGroupSize,
      static_cast<int>(W4A16G32AsymSpec::padded_k_groups(inter)),
      hidden,
      inter,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_w4_g32_asym_grouped_xmx_body<false>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,
            p.num_k_groups, p.padded_k_groups, p.group_pair_ids, p.group_stride, p.group_pair_ids,
            p.group_tok_wts, p.inter, static_cast<const sycl::half*>(p.x_mid), 0.0f, 0.0f,
            static_cast<sycl::half*>(p.pair_out_half), p.hidden);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_g32_asym_up_relu2_impl(sycl::queue& q,
                                                           const ::xedeek::MoeM1GateUpParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 8);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 32 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_wgs = (p.total_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_w4a16_g32_asym_m1_gu_body<SPLIT_K, true>(item, p);
                        });
}

inline sycl::event launch_moe_w4a16_g32_asym_up_relu2_grouped_xmx(
    sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),
      [p](sycl::nd_item<1> item)
          SYCL_ESIMD_KERNEL { moe_w4_g32_asym_grouped_gu_dispatch<true>(item, p); });
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_verify(
    sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_w4_g32_asym_grouped_verify_body<true, false, SPLIT_K>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,
            p.num_k_groups, p.padded_k_groups, p.group_tok_ids, p.group_stride, p.group_pair_ids,
            nullptr, p.hidden, static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,
            static_cast<sycl::half*>(p.out_mid), p.inter);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_g32_asym_up_relu2_grouped_verify(
    sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_w4_g32_asym_grouped_verify_body<false, true, SPLIT_K>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,
            p.num_k_groups, p.padded_k_groups, p.group_tok_ids, p.group_stride, p.group_pair_ids,
            nullptr, p.hidden, static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,
            static_cast<sycl::half*>(p.out_mid), p.inter);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_g32_asym_down_grouped_verify_stage1(
    sycl::queue& q, const ::xedeek::MoeGroupedDownStage1Params& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_w4_g32_asym_grouped_verify_body<false, false, SPLIT_K>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,
            p.num_k_groups, p.padded_k_groups, p.group_pair_ids, p.group_stride, p.group_pair_ids,
            p.group_tok_wts, p.inter, static_cast<const sycl::half*>(p.x_mid), 0.0f, 0.0f,
            static_cast<sycl::half*>(p.pair_out_half), p.hidden);
      });
}

void anchor_moe_w4a16_g32_asym_kernels(void (**out)()) {
  for_each_c<1, 8>([&](auto sk) {
    anchor_fns(out, &launch_moe_w4a16_g32_asym_gate_up_swiglu_impl<sk>,
               &launch_moe_w4a16_g32_asym_up_relu2_impl<sk>);
  });
  for_each_c<1, 2>(
      [&](auto sk) { anchor_fns(out, &launch_moe_w4a16_g32_asym_down_accum_impl<sk>); });
  anchor_fns(out, &launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_xmx,
             &launch_moe_w4a16_g32_asym_up_relu2_grouped_xmx,
             &launch_moe_w4a16_g32_asym_down_grouped_xmx_stage1,
             &launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_verify<8>,
             &launch_moe_w4a16_g32_asym_up_relu2_grouped_verify<8>,
             &launch_moe_w4a16_g32_asym_down_grouped_verify_stage1<4>);
}

}  // namespace xedeek::kernels::moe_slots_v1_abi
