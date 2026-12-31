#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_attn_common.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

namespace mamba2_detail {

ESIMD_INLINE float stable_softplus_f32(float x) {
  return (x > 20.0f) ? x : esimd::log(1.0f + esimd::exp(x));
}

ESIMD_INLINE esimd::simd<float, 16> silu16_f32(esimd::simd<float, 16> x) {
  return x / (1.0f + esimd::exp(-x));
}

// Strided causal depthwise conv1d (k=4) + optional bias + SiLU + 4-slot ring update.
// Reads xBC from `zxbc_in[tok * in_stride + in_offset + c_off]` and writes contiguous `xbc_out`.
ESIMD_INLINE void conv1d_silu_body(sycl::nd_item<1> item, const ::xedeek::Mamba2Conv1dParams& p) {
  const int cid = static_cast<int>(item.get_global_linear_id());
  if (cid >= p.num_chunks) return;
  const int pos0 = (p.ring_pos_dev != nullptr) ? p.ring_pos_dev[0] : p.ring_pos_imm;
  attn_detail::conv4_silu_ring_chunk<0>(
      cid, p.m, p.conv_dim, static_cast<size_t>(p.in_stride), static_cast<size_t>(p.in_offset),
      pos0, static_cast<const sycl::half*>(p.zxbc_in), p.conv_w, p.conv_bias,
      static_cast<sycl::half*>(p.conv_state), static_cast<sycl::half*>(p.xbc_out));
}

// Register-resident Mamba-2 SSD scan (ssm_state_size == 128, M == 1 decode and M > 1 prefill).
// Each thread owns one `(head, p)` row of `ssm_state[n_heads, head_dim, 128]` across all `m` tokens.
ESIMD_INLINE void ssd_scan_128_body(sycl::nd_item<1> item, const ::xedeek::Mamba2SsdScanParams& p) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStateLoad = xedeek::esimd_lsc::kLoadStream64;
  constexpr auto kStateStore = xedeek::esimd_lsc::kStoreStream64;

  const int row_id = static_cast<int>(item.get_global_linear_id());
  const int d_inner = p.n_heads * p.head_dim;
  if (row_id >= d_inner) return;

  const int h = row_id / p.head_dim;
  const int heads_per_group = p.n_heads / p.n_groups;
  const int g = h / heads_per_group;
  const size_t conv_dim =
      static_cast<size_t>(d_inner) + 2u * static_cast<size_t>(p.n_groups) * 128u;
  const size_t b_base = static_cast<size_t>(d_inner) + static_cast<size_t>(g) * 128u;
  const size_t c_base = b_base + static_cast<size_t>(p.n_groups) * 128u;
  const size_t in_stride = static_cast<size_t>(p.in_stride);
  const size_t dt_col = static_cast<size_t>(p.dt_offset + h);

  const float a_val = p.a_neg[h];
  const float d_val = p.d_skip[h];
  const float dt_b = p.dt_bias[h];
  const bool clamp_dt = (p.dt_max > 0.0f);

  float* state_ptr = p.ssm_state + static_cast<size_t>(row_id) * 128u;
  esimd::simd<float, 64> s0 = esimd::block_load<float, 64>(state_ptr, kStateLoad);
  esimd::simd<float, 64> s1 = esimd::block_load<float, 64>(state_ptr + 64, kStateLoad);

  const auto* zxbc = static_cast<const sycl::half*>(p.zxbc_in);
  const auto* xbc = static_cast<const sycl::half*>(p.xbc_conv);

  for (int tok = 0; tok < p.m; ++tok) {
    const float dt_raw = static_cast<float>(zxbc[static_cast<size_t>(tok) * in_stride + dt_col]);
    float dt = stable_softplus_f32(dt_raw + dt_b);
    if (clamp_dt) {
      if (dt < p.dt_min) dt = p.dt_min;
      if (dt > p.dt_max) dt = p.dt_max;
    }
    const float d_a = esimd::exp(dt * a_val);

    const size_t xbc_row = static_cast<size_t>(tok) * conv_dim;
    const float x_val = static_cast<float>(xbc[xbc_row + static_cast<size_t>(row_id)]);
    const float dtx = dt * x_val;

    esimd::simd<sycl::half, 128> bh =
        esimd::block_load<sycl::half, 128>(xbc + xbc_row + b_base, kLoadProps);
    const esimd::simd<float, 64> b0 = bh.select<64, 1>(0);
    const esimd::simd<float, 64> b1 = bh.select<64, 1>(64);

    s0 = s0 * d_a + b0 * dtx;
    s1 = s1 * d_a + b1 * dtx;

    esimd::simd<sycl::half, 128> ch =
        esimd::block_load<sycl::half, 128>(xbc + xbc_row + c_base, kLoadProps);
    const esimd::simd<float, 64> c0 = ch.select<64, 1>(0);
    const esimd::simd<float, 64> c1 = ch.select<64, 1>(64);

    const float y_val = esimd::reduce<float>(s0 * c0 + s1 * c1, std::plus<>{}) + d_val * x_val;
    p.y_out[static_cast<size_t>(tok) * static_cast<size_t>(d_inner) + static_cast<size_t>(row_id)] =
        y_val;
  }

  esimd::block_store<float, 64>(state_ptr, s0, kStateStore);
  esimd::block_store<float, 64>(state_ptr + 64, s1, kStateStore);
}

// Gated group-wise RMSNorm (`norm_before_gate = false`):
//   u = y * silu(z),  out = (u / sqrt(mean_g(u^2) + eps)) * norm_w
// Grid: 1D `m * n_groups` workgroups × 16 threads; supports any `group_size % 16 == 0`.
ESIMD_INLINE void gated_group_rmsnorm_body(sycl::nd_item<1> item,
                                           const ::xedeek::Mamba2GatedGroupRmsNormParams& p) {
  constexpr int kLocal = 16;
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached16;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream16;
  esimd::slm_init<static_cast<uint32_t>(kLocal) * sizeof(float)>();

  const int wg = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int tok = wg / p.n_groups;
  const int grp = wg - tok * p.n_groups;
  if (tok >= p.m) return;

  const int group_size = p.d_inner / p.n_groups;
  const size_t g_col = static_cast<size_t>(grp * group_size);
  const float* y_row = p.y_in + static_cast<size_t>(tok) * static_cast<size_t>(p.d_inner) + g_col;
  const auto* z_row =
      static_cast<const sycl::half*>(p.z_in) + static_cast<size_t>(tok) * p.z_stride + g_col;
  const float* nw_row = p.norm_w + g_col;
  auto* out_row = static_cast<sycl::half*>(p.out) +
                  static_cast<size_t>(tok) * static_cast<size_t>(p.d_inner) + g_col;

  float sq_sum = 0.0f;
  for (int off = lid * 16; off < group_size; off += kLocal * 16) {
    const esimd::simd<float, 16> yv = esimd::block_load<float, 16>(y_row + off, kLoadProps);
    const esimd::simd<float, 16> zv = esimd::block_load<sycl::half, 16>(z_row + off, kLoadProps);
    const esimd::simd<float, 16> uv = yv * silu16_f32(zv);
    sq_sum += esimd::reduce<float>(uv * uv, std::plus<>{});
  }

  esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * 4u, esimd::simd<float, 1>(sq_sum));
  esimd::barrier();
  const esimd::simd<float, kLocal> partials = esimd::slm_block_load<float, kLocal>(0u);
  const float mean_sq =
      esimd::reduce<float>(partials, std::plus<>{}) / static_cast<float>(group_size);
  const float inv_rms = attn_detail::rsqrt_nr(mean_sq + p.eps);

  for (int off = lid * 16; off < group_size; off += kLocal * 16) {
    const esimd::simd<float, 16> yv = esimd::block_load<float, 16>(y_row + off, kLoadProps);
    const esimd::simd<float, 16> zv = esimd::block_load<sycl::half, 16>(z_row + off, kLoadProps);
    const esimd::simd<float, 16> nw = esimd::block_load<float, 16>(nw_row + off, kLoadProps);
    const esimd::simd<float, 16> out_v = (yv * silu16_f32(zv) * inv_rms) * nw;
    esimd::block_store<sycl::half, 16>(out_row + off, esimd::simd<sycl::half, 16>(out_v),
                                       kStoreProps);
  }
}

}  // namespace mamba2_detail

inline sycl::event launch_mamba2_conv1d_silu(sycl::queue& q,
                                             const ::xedeek::Mamba2Conv1dParams& p) {
  constexpr size_t kLocal = 16u;
  const size_t num_wgs = (static_cast<size_t>(p.num_chunks) + kLocal - 1u) / kLocal;
  return q.parallel_for(esimd_lsc::nd_range_1d(num_wgs, kLocal),
                        [p](sycl::nd_item<1> item)
                            SYCL_ESIMD_KERNEL { mamba2_detail::conv1d_silu_body(item, p); });
}

inline sycl::event launch_mamba2_ssd_scan(sycl::queue& q, const ::xedeek::Mamba2SsdScanParams& p) {
  constexpr size_t kLocal = 16u;
  const size_t d_inner = static_cast<size_t>(p.n_heads) * static_cast<size_t>(p.head_dim);
  const size_t num_wgs = (d_inner + kLocal - 1u) / kLocal;
  return q.parallel_for(esimd_lsc::nd_range_1d(num_wgs, kLocal),
                        [p](sycl::nd_item<1> item)
                            SYCL_ESIMD_KERNEL { mamba2_detail::ssd_scan_128_body(item, p); });
}

inline sycl::event launch_mamba2_gated_group_rmsnorm(
    sycl::queue& q, const ::xedeek::Mamba2GatedGroupRmsNormParams& p) {
  constexpr size_t kLocal = 16u;
  const size_t num_wgs = static_cast<size_t>(p.m) * static_cast<size_t>(p.n_groups);
  return q.parallel_for(esimd_lsc::nd_range_1d(num_wgs, kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          mamba2_detail::gated_group_rmsnorm_body(item, p);
                        });
}

void anchor_mamba2_kernels(void (**out)()) {
  anchor_fns(out, &launch_mamba2_conv1d_silu, &launch_mamba2_ssd_scan,
             &launch_mamba2_gated_group_rmsnorm);
}

}  // namespace xedeek::kernels
