#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

namespace {

ESIMD_INLINE float nc_rsqrt_nr(float x) {
  const float r = esimd::rsqrt(x);
  return r * (1.5f - 0.5f * x * r * r);
}

ESIMD_INLINE float nc_sigmoid(float x) {
  const float c = (x < -60.0f) ? -60.0f : ((x > 60.0f) ? 60.0f : x);
  return 1.0f / (1.0f + esimd::exp(-c));
}

ESIMD_INLINE float nc_softplus(float x) {
  return (x > 20.0f) ? x : esimd::log(1.0f + esimd::exp(x));
}

ESIMD_INLINE uint32_t nc_float_to_ordered_u32(float f) {
  uint32_t u = 0u;
  __builtin_memcpy(&u, &f, sizeof(u));
  return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

template <int N>
ESIMD_INLINE esimd::simd<float, N> nc_clamped_relu2(esimd::simd<float, N> x, float clamp_scale) {
  esimd::simd<float, N> y = esimd::max(x, 0.0f);
  if (clamp_scale > 0.0f) {
    const esimd::simd<float, N> e = esimd::exp((-2.0f / clamp_scale) * y);
    y = clamp_scale * ((1.0f - e) / (1.0f + e));
  }
  return y * y;
}

// 1. In-place clamped squared-ReLU for dense FFN & shared expert activations (n % 64 == 0).
inline sycl::event launch_clamped_relu2_inplace(sycl::queue& q, sycl::half* x, int n,
                                                float clamp_scale) {
  constexpr int kLocal = 16;
  const int n_chunks = n / 64;
  const int num_wgs = (n_chunks + kLocal - 1) / kLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [n_chunks, x, clamp_scale](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int cid = static_cast<int>(item.get_global_linear_id());
        if (cid >= n_chunks) return;
        const size_t off = static_cast<size_t>(cid) * 64u;
        const esimd::simd<float, 64> xf =
            esimd::block_load<sycl::half, 64>(x + off, xedeek::esimd_lsc::kLoadCached64);
        const esimd::simd<float, 64> yf = nc_clamped_relu2<64>(xf, clamp_scale);
        esimd::block_store<sycl::half, 64>(x + off, esimd::simd<sycl::half, 64>(yf),
                                           xedeek::esimd_lsc::kStoreStream64);
      });
}

// 2. Broadcast FP16 token embeddings [m, dim] into FP32 wide residual streams [m, num_streams, dim].
inline sycl::event launch_wide_res_init(sycl::queue& q, const sycl::half* emb, float* streams,
                                        int m, int dim, int num_streams) {
  constexpr int kLocal = 16;
  const int dim_chunks = dim / 64;
  const int n_wgs = (dim_chunks + kLocal - 1) / kLocal;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n_wgs * kLocal)),
                        sycl::range<2>(1, kLocal)),
      [dim_chunks, dim, num_streams, emb, streams](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= dim_chunks) return;
        const size_t d_stride = static_cast<size_t>(dim);
        const size_t c_off = static_cast<size_t>(cid) * 64u;
        const esimd::simd<float, 64> xf = esimd::block_load<sycl::half, 64>(
            emb + static_cast<size_t>(tok) * d_stride + c_off, xedeek::esimd_lsc::kLoadCached64);
        const size_t s_base =
            static_cast<size_t>(tok) * static_cast<size_t>(num_streams) * d_stride;
        for (int s = 0; s < num_streams; ++s) {
          esimd::block_store<float, 64>(
              streams + s_base + static_cast<size_t>(s) * d_stride + c_off, xf,
              xedeek::esimd_lsc::kStoreStream64);
        }
      });
}

// 3. Fused FP32 3-stream Wide Residual read + FP32 RMSNorm -> FP16 [m, dim] (dim % 64 == 0, dim <= 4096).
inline sycl::event launch_wide_res_read_rmsnorm(sycl::queue& q, const float* streams,
                                                const float* read_w, const float* norm_w,
                                                sycl::half* out, int m, int dim, float eps) {
  constexpr int kLocal = 64;
  const int chunks = dim / 64;
  const float inv_dim = 1.0f / static_cast<float>(dim);
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [streams, read_w, norm_w, out, dim, chunks, inv_dim, eps](sycl::nd_item<1> item)
          SYCL_ESIMD_KERNEL {
            esimd::slm_init<static_cast<uint32_t>(kLocal) * sizeof(float)>();
            const int tok = static_cast<int>(item.get_group(0));
            const int lid = static_cast<int>(item.get_local_id(0));
            const size_t d_stride = static_cast<size_t>(dim);
            const size_t s_base = static_cast<size_t>(tok) * 3u * d_stride;

            esimd::simd<float, 64> v = 0.0f;
            float local_sq = 0.0f;
            if (lid < chunks) {
              const size_t c_off = static_cast<size_t>(lid) * 64u;
              const float r0 = read_w[0];
              const float r1 = read_w[1];
              const float r2 = read_w[2];
              const auto s0 = esimd::block_load<float, 64>(streams + s_base + 0u * d_stride + c_off,
                                                           xedeek::esimd_lsc::kLoadCached64);
              const auto s1 = esimd::block_load<float, 64>(streams + s_base + 1u * d_stride + c_off,
                                                           xedeek::esimd_lsc::kLoadCached64);
              const auto s2 = esimd::block_load<float, 64>(streams + s_base + 2u * d_stride + c_off,
                                                           xedeek::esimd_lsc::kLoadCached64);
              v = r0 * s0 + r1 * s1 + r2 * s2;
              local_sq = esimd::reduce<float>(v * v, std::plus<>{});
            }
            esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                             esimd::simd<float, 1>(local_sq));
            esimd::barrier();
            const auto all_sq = esimd::slm_block_load<float, kLocal>(0u);
            const float inv_rms =
                nc_rsqrt_nr(esimd::reduce<float>(all_sq, std::plus<>{}) * inv_dim + eps);
            if (lid < chunks) {
              const size_t c_off = static_cast<size_t>(lid) * 64u;
              const auto nw =
                  esimd::block_load<float, 64>(norm_w + c_off, xedeek::esimd_lsc::kLoadCached64);
              const esimd::simd<sycl::half, 64> yh = (v * inv_rms) * nw;
              esimd::block_store<sycl::half, 64>(out + static_cast<size_t>(tok) * d_stride + c_off,
                                                 yh, xedeek::esimd_lsc::kStoreStream64);
            }
          });
}

// 4. In-place FP32 3-stream Wide Residual write: streams[s] = ret[s] * streams[s] + write[s] * (u + extra?).
inline sycl::event launch_wide_res_write(sycl::queue& q, float* streams, const sycl::half* u,
                                         const sycl::half* extra, const float* ret_w,
                                         const float* write_w, int m, int dim) {
  constexpr int kLocal = 16;
  const int dim_chunks = dim / 64;
  const int n_wgs = (dim_chunks + kLocal - 1) / kLocal;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n_wgs * kLocal)),
                        sycl::range<2>(1, kLocal)),
      [dim_chunks, dim, streams, u, extra, ret_w, write_w](sycl::nd_item<2> item)
          SYCL_ESIMD_KERNEL {
            const int tok = static_cast<int>(item.get_group(0));
            const int cid = static_cast<int>(item.get_global_id(1));
            if (cid >= dim_chunks) return;
            const size_t d_stride = static_cast<size_t>(dim);
            const size_t c_off = static_cast<size_t>(cid) * 64u;
            const size_t tok_off = static_cast<size_t>(tok) * d_stride + c_off;

            esimd::simd<float, 64> delta =
                esimd::block_load<sycl::half, 64>(u + tok_off, xedeek::esimd_lsc::kLoadCached64);
            if (extra != nullptr) {
              delta += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(
                  extra + tok_off, xedeek::esimd_lsc::kLoadCached64));
            }

            const size_t s_base = static_cast<size_t>(tok) * 3u * d_stride + c_off;
#pragma unroll
            for (int s = 0; s < 3; ++s) {
              float* sp = streams + s_base + static_cast<size_t>(s) * d_stride;
              const esimd::simd<float, 64> cur =
                  esimd::block_load<float, 64>(sp, xedeek::esimd_lsc::kLoadCached64);
              const esimd::simd<float, 64> nxt = ret_w[s] * cur + write_w[s] * delta;
              esimd::block_store<float, 64>(sp, nxt, xedeek::esimd_lsc::kStoreStream64);
            }
          });
}

// 5. NemoChonk MoE router (num_experts <= 512, top_k <= 16, sigmoid + score/logit bias + renorm * scale).
inline sycl::event launch_nemochonk_router_topk(sycl::queue& q, const sycl::half* x,
                                                const sycl::half* router_w,
                                                const float* router_bias, int32_t* out_ids,
                                                float* out_wts, int num_experts, int hidden,
                                                int top_k, float routed_scale,
                                                int bias_in_score_space, int m) {
  constexpr int kLocal = 32;
  const int num_c32 = hidden / 32;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [x, hidden, num_c32, num_experts, router_w, router_bias, top_k, routed_scale,
       bias_in_score_space, out_ids, out_wts](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kMaxE = 512u;
        constexpr uint32_t kKeysOff = kMaxE * sizeof(float);
        esimd::slm_init<kMaxE * 2u * sizeof(float)>();
        const int tok = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

        for (int e = lid; e < static_cast<int>(kMaxE); e += kLocal) {
          float score = 0.0f;
          float key = -1e38f;
          if (e < num_experts) {
            const sycl::half* w_row = router_w + static_cast<size_t>(e) * hidden;
            esimd::simd<float, 32> acc = 0.0f;
            for (int c = 0; c < num_c32; ++c) {
              acc += esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                         x_row + c * 32, xedeek::esimd_lsc::kLoadCached32)) *
                     esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                         w_row + c * 32, xedeek::esimd_lsc::kLoadStream32));
            }
            const float logit = esimd::reduce<float>(acc, std::plus<>{});
            const float bias = (router_bias != nullptr) ? router_bias[e] : 0.0f;
            if (bias_in_score_space != 0) {
              score = nc_sigmoid(logit);
              key = score + bias;
            } else {
              score = nc_sigmoid(logit + bias);
              key = score;
            }
          }
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(e) * sizeof(float), score);
          esimd::slm_scalar_store<float>(kKeysOff + static_cast<uint32_t>(e) * sizeof(float), key);
        }
        esimd::barrier();

        if (lid == 0) {
          const int n_chunks = (num_experts + 31) / 32;
          int32_t best_ids[16];
          float best_scores[16];
          float sum_scores = 0.0f;
          for (int k = 0; k < top_k; ++k) {
            float mx = -1e37f;
            int idx = 0;
            for (int ch = 0; ch < n_chunks; ++ch) {
              const auto kv =
                  esimd::slm_block_load<float, 32>(kKeysOff + static_cast<uint32_t>(ch) * 128u);
              const float cm = esimd::hmax<float>(kv);
              if (cm > mx) {
                const int base_e = ch * 32;
                const int lim = (base_e + 32 < num_experts) ? 32 : (num_experts - base_e);
                for (int lane = 0; lane < lim; ++lane) {
                  const float v = kv[lane];
                  if (v > mx) {
                    mx = v;
                    idx = base_e + lane;
                  }
                }
              }
            }
            best_ids[k] = idx;
            const float sc =
                esimd::slm_scalar_load<float>(static_cast<uint32_t>(idx) * sizeof(float));
            best_scores[k] = sc;
            sum_scores += sc;
            esimd::slm_scalar_store<float>(kKeysOff + static_cast<uint32_t>(idx) * sizeof(float),
                                           -1e38f);
          }
          const float scale_inv = (sum_scores > 0.0f) ? (routed_scale / sum_scores) : 0.0f;
          int32_t* id_dst = out_ids + static_cast<size_t>(tok) * top_k;
          float* wt_dst = out_wts + static_cast<size_t>(tok) * top_k;
          for (int k = 0; k < top_k; ++k) {
            id_dst[k] = best_ids[k];
            wt_dst[k] = best_scores[k] * scale_inv;
          }
        }
      });
}

// 6. NemoChonk GDP Householder=3 recurrence (d_k=128, d_v=64, R=3) + fused gated per-head RMSNorm.
// State layout: [n_heads, 64, 128] FP32 (32 threads/WG x 2 rows = 32 GRFs/thread -> 0 B spill).
// qkv_in layout per token: [q: H*128, k: H*3*128, v: H*3*64] FP16 (post-conv1d+SiLU).
// dbg_in layout per token: [decay: H, beta: H*3, gate: H*64] FP16.
inline sycl::event launch_gdp_step(sycl::queue& q, const sycl::half* qkv_in,
                                   const sycl::half* dbg_in, const float* a_log,
                                   const float* dt_bias, const float* o_norm_w, float* state,
                                   sycl::half* out, int m, int n_heads, float norm_eps,
                                   float decay_lb, float* state_snaps) {
  constexpr int kLocal = 32;
  const int qkv_stride = n_heads * 704;
  const int dbg_stride = n_heads * 68;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_heads) * kLocal),
                        sycl::range<1>(kLocal)),
      [qkv_in, dbg_in, a_log, dt_bias, o_norm_w, state, out, m, n_heads, qkv_stride, dbg_stride,
       norm_eps, decay_lb, state_snaps](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        // SLM: [0..512) q_scaled, [512..1024) k0, [1024..1536) k1, [1536..2048) k2, [2048..2176) sq[32]
        constexpr uint32_t kSqOff = 2048u;
        esimd::slm_init<kSqOff + static_cast<uint32_t>(kLocal) * sizeof(float)>();

        const int h = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int v_base = lid * 2;

        float* st_head = state + static_cast<size_t>(h) * 64u * 128u;
        esimd::simd<float, 64> s0_lo = esimd::block_load<float, 64>(
            st_head + static_cast<size_t>(v_base + 0) * 128u, xedeek::esimd_lsc::kLoadStream64);
        esimd::simd<float, 64> s0_hi =
            esimd::block_load<float, 64>(st_head + static_cast<size_t>(v_base + 0) * 128u + 64u,
                                         xedeek::esimd_lsc::kLoadStream64);
        esimd::simd<float, 64> s1_lo = esimd::block_load<float, 64>(
            st_head + static_cast<size_t>(v_base + 1) * 128u, xedeek::esimd_lsc::kLoadStream64);
        esimd::simd<float, 64> s1_hi =
            esimd::block_load<float, 64>(st_head + static_cast<size_t>(v_base + 1) * 128u + 64u,
                                         xedeek::esimd_lsc::kLoadStream64);

        const float neg_exp_a = -esimd::exp(a_log[h]);
        const float dtb = dt_bias[h];
        const float nw0 = o_norm_w[static_cast<size_t>(h) * 64u + v_base + 0];
        const float nw1 = o_norm_w[static_cast<size_t>(h) * 64u + v_base + 1];
        const size_t q_head_off = static_cast<size_t>(h) * 128u;
        const size_t k_head_off =
            static_cast<size_t>(n_heads) * 128u + static_cast<size_t>(h) * 384u;
        const size_t v_head_off =
            static_cast<size_t>(n_heads) * 512u + static_cast<size_t>(h) * 192u;
        const size_t beta_head_off = static_cast<size_t>(n_heads) + static_cast<size_t>(h) * 3u;
        const size_t gate_head_off =
            static_cast<size_t>(n_heads) * 4u + static_cast<size_t>(h) * 64u;
        constexpr float kInvSqrt128 = 0.08838834764831845f;

        for (int t = 0; t < m; ++t) {
          const sycl::half* qkv_t = qkv_in + static_cast<size_t>(t) * qkv_stride;
          const sycl::half* dbg_t = dbg_in + static_cast<size_t>(t) * dbg_stride;

          // Threads 0..3 collaboratively load and L2-normalize q (scaled by 1/sqrt(128)) and k[0..2].
          if (lid < 4) {
            const sycl::half* src_ptr =
                (lid == 0) ? (qkv_t + q_head_off)
                           : (qkv_t + k_head_off + static_cast<size_t>(lid - 1) * 128u);
            esimd::simd<float, 64> lo =
                esimd::block_load<sycl::half, 64>(src_ptr, xedeek::esimd_lsc::kLoadCached64);
            esimd::simd<float, 64> hi =
                esimd::block_load<sycl::half, 64>(src_ptr + 64, xedeek::esimd_lsc::kLoadCached64);
            const float sq = esimd::reduce<float>(lo * lo + hi * hi, std::plus<>{}) + 1e-6f;
            const float inv = nc_rsqrt_nr(sq) * ((lid == 0) ? kInvSqrt128 : 1.0f);
            lo *= inv;
            hi *= inv;
            const uint32_t slm_off = static_cast<uint32_t>(lid) * 512u;
            esimd::slm_block_store<float, 64>(slm_off, lo);
            esimd::slm_block_store<float, 64>(slm_off + 256u, hi);
          }
          esimd::barrier();

          float g_log = neg_exp_a * nc_softplus(static_cast<float>(dbg_t[h]) + dtb);
          if (decay_lb > -1e20f && g_log < decay_lb) g_log = decay_lb;
          const float g = esimd::exp(g_log);
          s0_lo *= g;
          s0_hi *= g;
          s1_lo *= g;
          s1_hi *= g;

#pragma unroll
          for (int r = 0; r < 3; ++r) {
            const uint32_t k_off = static_cast<uint32_t>(r + 1) * 512u;
            const auto kr_lo = esimd::slm_block_load<float, 64>(k_off);
            const auto kr_hi = esimd::slm_block_load<float, 64>(k_off + 256u);
            const float beta = nc_sigmoid(static_cast<float>(dbg_t[beta_head_off + r]));
            const sycl::half* vp = qkv_t + v_head_off + static_cast<size_t>(r) * 64u + v_base;
            const float vr0 = static_cast<float>(vp[0]);
            const float vr1 = static_cast<float>(vp[1]);

            const float d0 =
                (vr0 - esimd::reduce<float>(s0_lo * kr_lo + s0_hi * kr_hi, std::plus<>{})) * beta;
            s0_lo += d0 * kr_lo;
            s0_hi += d0 * kr_hi;

            const float d1 =
                (vr1 - esimd::reduce<float>(s1_lo * kr_lo + s1_hi * kr_hi, std::plus<>{})) * beta;
            s1_lo += d1 * kr_lo;
            s1_hi += d1 * kr_hi;
          }

          const auto q_lo = esimd::slm_block_load<float, 64>(0u);
          const auto q_hi = esimd::slm_block_load<float, 64>(256u);
          const float o0 = esimd::reduce<float>(s0_lo * q_lo + s0_hi * q_hi, std::plus<>{});
          const float o1 = esimd::reduce<float>(s1_lo * q_lo + s1_hi * q_hi, std::plus<>{});

          // RMSNormGated with norm_before_gate = false: RMSNorm(o * silu(gate)) * o_norm_w.
          const sycl::half* gp = dbg_t + gate_head_off + v_base;
          const float g0 = static_cast<float>(gp[0]);
          const float g1 = static_cast<float>(gp[1]);
          const float z0 = o0 * (g0 * nc_sigmoid(g0));
          const float z1 = o1 * (g1 * nc_sigmoid(g1));
          const float local_sq = z0 * z0 + z1 * z1;
          esimd::slm_block_store<float, 1>(kSqOff + static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(local_sq));
          esimd::barrier();
          const auto all_sq = esimd::slm_block_load<float, kLocal>(kSqOff);
          const float inv_rms =
              nc_rsqrt_nr(esimd::reduce<float>(all_sq, std::plus<>{}) * (1.0f / 64.0f) + norm_eps);
          sycl::half* out_p =
              out + (static_cast<size_t>(t) * n_heads + static_cast<size_t>(h)) * 64u + v_base;
          out_p[0] = sycl::half((z0 * inv_rms) * nw0);
          out_p[1] = sycl::half((z1 * inv_rms) * nw1);
          if (state_snaps != nullptr && t + 1 < m) {
            float* snap_head =
                state_snaps +
                (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                    64u * 128u;
            esimd::block_store<float, 64>(snap_head + static_cast<size_t>(v_base + 0) * 128u, s0_lo,
                                          xedeek::esimd_lsc::kStoreStream64);
            esimd::block_store<float, 64>(snap_head + static_cast<size_t>(v_base + 0) * 128u + 64u,
                                          s0_hi, xedeek::esimd_lsc::kStoreStream64);
            esimd::block_store<float, 64>(snap_head + static_cast<size_t>(v_base + 1) * 128u, s1_lo,
                                          xedeek::esimd_lsc::kStoreStream64);
            esimd::block_store<float, 64>(snap_head + static_cast<size_t>(v_base + 1) * 128u + 64u,
                                          s1_hi, xedeek::esimd_lsc::kStoreStream64);
          }
          if (t + 1 < m) esimd::barrier();
        }

        esimd::block_store<float, 64>(st_head + static_cast<size_t>(v_base + 0) * 128u, s0_lo,
                                      xedeek::esimd_lsc::kStoreStream64);
        esimd::block_store<float, 64>(st_head + static_cast<size_t>(v_base + 0) * 128u + 64u, s0_hi,
                                      xedeek::esimd_lsc::kStoreStream64);
        esimd::block_store<float, 64>(st_head + static_cast<size_t>(v_base + 1) * 128u, s1_lo,
                                      xedeek::esimd_lsc::kStoreStream64);
        esimd::block_store<float, 64>(st_head + static_cast<size_t>(v_base + 1) * 128u + 64u, s1_hi,
                                      xedeek::esimd_lsc::kStoreStream64);
      });
}

// 7. Exact FP32-accum LayerNorm (weight + bias) -> FP16 [m, dim] (dim % 64 == 0, dim <= 4096).
inline sycl::event launch_layernorm_f16(sycl::queue& q, const sycl::half* x, const float* w,
                                        const float* b, sycl::half* out, int m, int dim,
                                        float eps) {
  constexpr int kLocal = 64;
  const int chunks = dim / 64;
  const float inv_dim = 1.0f / static_cast<float>(dim);
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [x, w, b, out, dim, chunks, inv_dim, eps](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<static_cast<uint32_t>(kLocal) * 2u * sizeof(float)>();
        const int tok = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const size_t d_stride = static_cast<size_t>(dim);

        esimd::simd<float, 64> xf = 0.0f;
        float local_sum = 0.0f;
        if (lid < chunks) {
          xf = esimd::block_load<sycl::half, 64>(
              x + static_cast<size_t>(tok) * d_stride + static_cast<size_t>(lid) * 64u,
              xedeek::esimd_lsc::kLoadCached64);
          local_sum = esimd::reduce<float>(xf, std::plus<>{});
        }
        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_sum));
        esimd::barrier();
        const float mean =
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) * inv_dim;

        esimd::simd<float, 64> dx = 0.0f;
        float local_var = 0.0f;
        if (lid < chunks) {
          dx = xf - mean;
          local_var = esimd::reduce<float>(dx * dx, std::plus<>{});
        }
        constexpr uint32_t kVarOff = static_cast<uint32_t>(kLocal) * sizeof(float);
        esimd::slm_block_store<float, 1>(kVarOff + static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_var));
        esimd::barrier();
        const float inv_std = nc_rsqrt_nr(
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(kVarOff), std::plus<>{}) *
                inv_dim +
            eps);

        if (lid < chunks) {
          const size_t c_off = static_cast<size_t>(lid) * 64u;
          const auto wf = esimd::block_load<float, 64>(w + c_off, xedeek::esimd_lsc::kLoadCached64);
          const auto bf = esimd::block_load<float, 64>(b + c_off, xedeek::esimd_lsc::kLoadCached64);
          const esimd::simd<sycl::half, 64> yh = (dx * inv_std) * wf + bf;
          esimd::block_store<sycl::half, 64>(out + static_cast<size_t>(tok) * d_stride + c_off, yh,
                                             xedeek::esimd_lsc::kStoreStream64);
        }
      });
}

// 8. Scatter MQA-1 K and V slices from fused qkv_in [m, q_dim + 2*head_dim] into FP16 KV caches.
inline sycl::event launch_dsa_kv_scatter(sycl::queue& q, const sycl::half* qkv_in,
                                         sycl::half* k_cache, sycl::half* v_cache, int m, int q_dim,
                                         int head_dim, int qkv_stride, int start_pos) {
  constexpr int kLocal = 16;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [qkv_in, k_cache, v_cache, q_dim, head_dim, qkv_stride,
       start_pos](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int vec = head_dim / kLocal;
        if (vec != 16) return;
        const size_t dst_off =
            static_cast<size_t>(start_pos + tok) * static_cast<size_t>(head_dim) +
            static_cast<size_t>(lid) * 16u;
        const sycl::half* src = qkv_in + static_cast<size_t>(tok) * static_cast<size_t>(qkv_stride);
        const auto kv = esimd::block_load<sycl::half, 16>(
            src + q_dim + static_cast<size_t>(lid) * 16u, xedeek::esimd_lsc::kLoadCached32);
        const auto vv = esimd::block_load<sycl::half, 16>(
            src + q_dim + head_dim + static_cast<size_t>(lid) * 16u,
            xedeek::esimd_lsc::kLoadCached32);
        esimd::block_store<sycl::half, 16>(k_cache + dst_off, kv,
                                           xedeek::esimd_lsc::kStoreStream32);
        esimd::block_store<sycl::half, 16>(v_cache + dst_off, vv,
                                           xedeek::esimd_lsc::kStoreStream32);
      });
}

// 9. Exact DSA Lightning Indexer causal scores (n_heads=4, head_dim=128).
// score[q_idx, k_idx] = sum_{h=0..3} (iw[q_idx, h] * inv_sqrt_hd) * relu(iq[q_idx, h] . ik[k_idx]).
inline sycl::event launch_dsa_indexer_scores(sycl::queue& q, const sycl::half* iq,
                                             const sycl::half* ik_cache, const sycl::half* iw,
                                             float* scores_out, int q_len, int kv_len,
                                             int start_pos, int score_stride, int iw_stride,
                                             float inv_sqrt_hd) {
  constexpr int kLocal = 16;
  const int k_wgs = (kv_len + kLocal - 1) / kLocal;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(q_len), static_cast<size_t>(k_wgs * kLocal)),
          sycl::range<2>(1, kLocal)),
      [iq, ik_cache, iw, scores_out, kv_len, start_pos, score_stride, iw_stride,
       inv_sqrt_hd](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<4u * 128u * sizeof(float)>();
        const int q_idx = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int k_idx = static_cast<int>(item.get_global_id(1));

        if (lid < 4) {
          const sycl::half* qh =
              iq + (static_cast<size_t>(q_idx) * 4u + static_cast<size_t>(lid)) * 128u;
          esimd::simd<sycl::half, 128> qv =
              esimd::block_load<sycl::half, 128>(qh, xedeek::esimd_lsc::kLoadCached64);
          const esimd::simd<float, 64> lo = qv.select<64, 1>(0);
          const esimd::simd<float, 64> hi = qv.select<64, 1>(64);
          esimd::slm_block_store<float, 64>(static_cast<uint32_t>(lid) * 512u, lo);
          esimd::slm_block_store<float, 64>(static_cast<uint32_t>(lid) * 512u + 256u, hi);
        }
        esimd::barrier();

        if (k_idx >= kv_len) return;
        float* dst = scores_out + static_cast<size_t>(q_idx) * score_stride + k_idx;
        if (k_idx > start_pos + q_idx) {
          *dst = -1e30f;
          return;
        }
        esimd::simd<sycl::half, 128> kv = esimd::block_load<sycl::half, 128>(
            ik_cache + static_cast<size_t>(k_idx) * 128u, xedeek::esimd_lsc::kLoadStream64);
        const esimd::simd<float, 64> k0 = kv.select<64, 1>(0);
        const esimd::simd<float, 64> k1 = kv.select<64, 1>(64);
        const esimd::simd<float, 4> w4 = esimd::block_load<sycl::half, 4>(
            iw + static_cast<size_t>(q_idx) * iw_stride, xedeek::esimd_lsc::kLoadCached8);
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const auto q0 = esimd::slm_block_load<float, 64>(static_cast<uint32_t>(h) * 512u);
          const auto q1 = esimd::slm_block_load<float, 64>(static_cast<uint32_t>(h) * 512u + 256u);
          const float dot = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
          if (dot > 0.0f) {
            total += static_cast<float>(w4[h]) * inv_sqrt_hd * dot;
          }
        }
        *dst = total;
      });
}

// 10. Exact 4-pass 8-bit FP32 Radix-Select top-K for DSA indexer scores (ascending token IDs).
inline sycl::event launch_dsa_radix_topk(sycl::queue& q, const float* scores, int32_t* out_ids,
                                         int q_len, int start_pos, int score_stride, int topk) {
  constexpr int kThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kThreads * sizeof(uint32_t);
  constexpr uint32_t kBinTotOff = kHistBytes;
  constexpr uint32_t kMetaOff = kHistBytes + 256u * sizeof(uint32_t);
  constexpr uint32_t kSlmBytes = kMetaOff + 128u * sizeof(uint32_t);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(q_len) * kThreads),
                        sycl::range<1>(kThreads)),
      [scores, out_ids, start_pos, score_stride, topk](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int q_idx = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        const int n_kv = start_pos + q_idx + 1;
        int32_t* row_out = out_ids + static_cast<size_t>(q_idx) * topk;

        if (n_kv <= topk) {
          for (int i = tid; i < topk; i += kThreads) {
            row_out[i] = (i < n_kv) ? i : -1;
          }
          return;
        }

        const float* row_scores = scores + static_cast<size_t>(q_idx) * score_stride;
        if (tid == 0) {
          esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, 0u);
          esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, 0u);
          esimd::slm_scalar_store<uint32_t>(kMetaOff + 8u, static_cast<uint32_t>(topk));
          esimd::slm_scalar_store<uint32_t>(kMetaOff + 16u, 0u);
        }
        esimd::barrier();

        const esimd::simd<uint32_t, 32> zero32 = 0u;
        for (int pass = 0; pass < 4; ++pass) {
          if (esimd::slm_scalar_load<uint32_t>(kMetaOff + 16u) != 0u) break;
          const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
          const uint32_t prefix_val = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
          const uint32_t prefix_mask = esimd::slm_scalar_load<uint32_t>(kMetaOff + 4u);

          const int bin_start = tid * 8;
          for (int b = bin_start; b < bin_start + 8; ++b) {
            esimd::slm_block_store<uint32_t, 32>(static_cast<uint32_t>(b) * 128u, zero32);
          }
          esimd::barrier();

          const int n_vec = (n_kv / 16) * 16;
          for (int base = tid * 16; base < n_vec; base += kThreads * 16) {
            esimd::simd<float, 16> sv =
                esimd::block_load<float, 16>(row_scores + base, xedeek::esimd_lsc::kLoadStream4);
            const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
            const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
            esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
            keys.merge(~uv, neg);
            uint32_t mask = esimd::pack_mask((keys & prefix_mask) == prefix_val);
            while (mask != 0u) {
              const int lane = __builtin_ctz(mask);
              mask &= (mask - 1u);
              const uint32_t bin = (static_cast<uint32_t>(keys[lane]) >> shift) & 0xFFu;
              const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
              esimd::slm_scalar_store<uint32_t>(addr, esimd::slm_scalar_load<uint32_t>(addr) + 1u);
            }
          }
          for (int i = n_vec + tid; i < n_kv; i += kThreads) {
            const uint32_t key = nc_float_to_ordered_u32(row_scores[i]);
            if ((key & prefix_mask) == prefix_val) {
              const uint32_t bin = (key >> shift) & 0xFFu;
              const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
              esimd::slm_scalar_store<uint32_t>(addr, esimd::slm_scalar_load<uint32_t>(addr) + 1u);
            }
          }
          esimd::barrier();

          esimd::simd<uint32_t, 8> my_bins;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t b = static_cast<uint32_t>(bin_start + j);
            my_bins[j] = esimd::reduce<uint32_t>(esimd::slm_block_load<uint32_t, 32>(b * 128u),
                                                 std::plus<>{});
          }
          esimd::slm_block_store<uint32_t, 8>(kBinTotOff + static_cast<uint32_t>(tid) * 32u,
                                              my_bins);
          esimd::barrier();

          if (tid == 0) {
            uint32_t rem_k = esimd::slm_scalar_load<uint32_t>(kMetaOff + 8u);
            uint32_t chosen_bin = 0u;
            uint32_t chosen_cnt = 0u;
            for (int g = 15; g >= 0; --g) {
              const auto chunk16 =
                  esimd::slm_block_load<uint32_t, 16>(kBinTotOff + static_cast<uint32_t>(g) * 64u);
              const uint32_t grp_sum = esimd::reduce<uint32_t>(chunk16, std::plus<>{});
              if (grp_sum >= rem_k) {
                for (int lane = 15; lane >= 0; --lane) {
                  const uint32_t c = static_cast<uint32_t>(chunk16[lane]);
                  if (c >= rem_k) {
                    chosen_bin = static_cast<uint32_t>(g * 16 + lane);
                    chosen_cnt = c;
                    break;
                  }
                  rem_k -= c;
                }
                break;
              }
              rem_k -= grp_sum;
            }
            esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, prefix_val | (chosen_bin << shift));
            esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, prefix_mask | (0xFFu << shift));
            esimd::slm_scalar_store<uint32_t>(kMetaOff + 8u, rem_k);
            if (chosen_cnt == rem_k) {
              esimd::slm_scalar_store<uint32_t>(kMetaOff + 16u, 1u);
            }
          }
          esimd::barrier();
        }

        const uint32_t thresh_key = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
        const uint32_t rem_eq = esimd::slm_scalar_load<uint32_t>(kMetaOff + 8u);
        const int chunk = (n_kv + kThreads - 1) / kThreads;
        const int b_start = tid * chunk;
        const int b_end = (b_start + chunk < n_kv) ? (b_start + chunk) : n_kv;

        uint32_t my_gt = 0u;
        uint32_t my_eq = 0u;
        int i = b_start;
        for (; i + 16 <= b_end; i += 16) {
          esimd::simd<float, 16> sv =
              esimd::block_load<float, 16>(row_scores + i, xedeek::esimd_lsc::kLoadStream4);
          const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
          const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
          esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
          keys.merge(~uv, neg);
          my_gt += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys > thresh_key)));
          my_eq += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys == thresh_key)));
        }
        for (; i < b_end; ++i) {
          const uint32_t key = nc_float_to_ordered_u32(row_scores[i]);
          if (key > thresh_key) {
            ++my_gt;
          } else if (key == thresh_key) {
            ++my_eq;
          }
        }
        esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(16 + tid) * 4u, my_gt);
        esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(48 + tid) * 4u, my_eq);
        esimd::barrier();

        if (tid == 0) {
          const auto g_vec = esimd::slm_block_load<uint32_t, 32>(kMetaOff + 16u * 4u);
          const auto e_vec = esimd::slm_block_load<uint32_t, 32>(kMetaOff + 48u * 4u);
          esimd::simd<uint32_t, 32> g_off;
          esimd::simd<uint32_t, 32> e_off;
          uint32_t gt_acc = 0u;
          uint32_t eq_acc = 0u;
#pragma unroll
          for (int t = 0; t < kThreads; ++t) {
            g_off[t] = gt_acc;
            e_off[t] = eq_acc;
            gt_acc += static_cast<uint32_t>(g_vec[t]);
            eq_acc += static_cast<uint32_t>(e_vec[t]);
          }
          esimd::slm_block_store<uint32_t, 32>(kMetaOff + 80u * 4u, g_off);
          esimd::slm_block_store<uint32_t, 32>(kMetaOff + 16u * 4u, e_off);
        }
        esimd::barrier();

        const uint32_t my_gt_off =
            esimd::slm_scalar_load<uint32_t>(kMetaOff + static_cast<uint32_t>(80 + tid) * 4u);
        const uint32_t my_eq_off =
            esimd::slm_scalar_load<uint32_t>(kMetaOff + static_cast<uint32_t>(16 + tid) * 4u);
        const uint32_t eq_before = (my_eq_off < rem_eq) ? my_eq_off : rem_eq;
        uint32_t my_eq_budget =
            (my_eq_off < rem_eq) ? (((rem_eq - my_eq_off) < my_eq) ? (rem_eq - my_eq_off) : my_eq)
                                 : 0u;

        int out_pos = static_cast<int>(my_gt_off + eq_before);
        for (int j = b_start; j < b_end && out_pos < topk; ++j) {
          const uint32_t key = nc_float_to_ordered_u32(row_scores[j]);
          if (key > thresh_key) {
            row_out[out_pos++] = j;
          } else if (key == thresh_key && my_eq_budget > 0u) {
            --my_eq_budget;
            row_out[out_pos++] = j;
          }
        }
      });
}

// 11. NoPE MQA-1 Attention (n_heads <= 16, n_kv_heads=1, head_dim=256) with SLM K/V broadcast.
// Supports both dense causal (topk_ids == nullptr or causal_len <= topk) and sparse top-K gather,
// as well as split-KV decode (num_splits > 1 -> partial_o / partial_ml).
inline sycl::event launch_dsa_mqa256_fwd(sycl::queue& q, const sycl::half* q_in,
                                         const sycl::half* k_cache, const sycl::half* v_cache,
                                         const int32_t* topk_ids, sycl::half* out, float* partial_o,
                                         float* partial_ml, int q_len, int start_pos, int topk,
                                         int q_stride, int n_heads, int num_splits, float scale) {
  constexpr int kLocal = 16;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(q_len), static_cast<size_t>(num_splits * kLocal)),
          sycl::range<2>(1, kLocal)),
      [q_in, k_cache, v_cache, topk_ids, out, partial_o, partial_ml, start_pos, topk, q_stride,
       n_heads, num_splits, scale](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        // SLM: [0..1024) K[256] FP32, [1024..2048) V[256] FP32.
        constexpr uint32_t kVOff = 1024u;
        esimd::slm_init<2048u>();

        const int q_idx = static_cast<int>(item.get_group(0));
        const int sp = static_cast<int>(item.get_group(1));
        const int h = static_cast<int>(item.get_local_id(1));
        const bool active_h = (h < n_heads);

        esimd::simd<float, 64> q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (active_h) {
          const sycl::half* q_ptr =
              q_in + static_cast<size_t>(q_idx) * q_stride + static_cast<size_t>(h) * 256u;
          q0 = esimd::block_load<sycl::half, 64>(q_ptr + 0, xedeek::esimd_lsc::kLoadCached64);
          q1 = esimd::block_load<sycl::half, 64>(q_ptr + 64, xedeek::esimd_lsc::kLoadCached64);
          q2 = esimd::block_load<sycl::half, 64>(q_ptr + 128, xedeek::esimd_lsc::kLoadCached64);
          q3 = esimd::block_load<sycl::half, 64>(q_ptr + 192, xedeek::esimd_lsc::kLoadCached64);
        }

        const int causal_len = start_pos + q_idx + 1;
        const bool use_sparse = (topk_ids != nullptr) && (causal_len > topk);
        const int eff_len = use_sparse ? topk : causal_len;
        const int per_split = (eff_len + num_splits - 1) / num_splits;
        const int j_start = sp * per_split;
        const int j_end = (j_start + per_split < eff_len) ? (j_start + per_split) : eff_len;

        esimd::simd<float, 64> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float m_i = -1e30f;
        float l_i = 0.0f;

        for (int j = j_start; j < j_end; ++j) {
          const int k_idx = use_sparse ? topk_ids[static_cast<size_t>(q_idx) * topk + j] : j;
          if (k_idx < 0 || k_idx >= causal_len) continue;

          // All 16 threads cooperatively load K[k_idx] & V[k_idx] (16 FP16 each) into SLM.
          const size_t kv_off = static_cast<size_t>(k_idx) * 256u + static_cast<size_t>(h) * 16u;
          const esimd::simd<float, 16> kf =
              esimd::block_load<sycl::half, 16>(k_cache + kv_off, xedeek::esimd_lsc::kLoadStream32);
          const esimd::simd<float, 16> vf =
              esimd::block_load<sycl::half, 16>(v_cache + kv_off, xedeek::esimd_lsc::kLoadStream32);
          esimd::slm_block_store<float, 16>(static_cast<uint32_t>(h) * 64u, kf);
          esimd::slm_block_store<float, 16>(kVOff + static_cast<uint32_t>(h) * 64u, vf);
          esimd::barrier();

          if (active_h) {
            float dot = 0.0f;
            dot += esimd::reduce<float>(q0 * esimd::slm_block_load<float, 64>(0u), std::plus<>{});
            dot += esimd::reduce<float>(q1 * esimd::slm_block_load<float, 64>(256u), std::plus<>{});
            dot += esimd::reduce<float>(q2 * esimd::slm_block_load<float, 64>(512u), std::plus<>{});
            dot += esimd::reduce<float>(q3 * esimd::slm_block_load<float, 64>(768u), std::plus<>{});
            const float score = dot * scale;
            const float m_new = (score > m_i) ? score : m_i;
            const float alpha = esimd::exp(m_i - m_new);
            const float p = esimd::exp(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            a0 = a0 * alpha + p * esimd::slm_block_load<float, 64>(kVOff + 0u);
            a1 = a1 * alpha + p * esimd::slm_block_load<float, 64>(kVOff + 256u);
            a2 = a2 * alpha + p * esimd::slm_block_load<float, 64>(kVOff + 512u);
            a3 = a3 * alpha + p * esimd::slm_block_load<float, 64>(kVOff + 768u);
          }
          esimd::barrier();
        }

        if (!active_h) return;
        if (num_splits == 1) {
          const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
          sycl::half* dst =
              out + (static_cast<size_t>(q_idx) * n_heads + static_cast<size_t>(h)) * 256u;
          esimd::block_store<sycl::half, 64>(dst + 0, esimd::simd<sycl::half, 64>(a0 * inv_l),
                                             xedeek::esimd_lsc::kStoreStream64);
          esimd::block_store<sycl::half, 64>(dst + 64, esimd::simd<sycl::half, 64>(a1 * inv_l),
                                             xedeek::esimd_lsc::kStoreStream64);
          esimd::block_store<sycl::half, 64>(dst + 128, esimd::simd<sycl::half, 64>(a2 * inv_l),
                                             xedeek::esimd_lsc::kStoreStream64);
          esimd::block_store<sycl::half, 64>(dst + 192, esimd::simd<sycl::half, 64>(a3 * inv_l),
                                             xedeek::esimd_lsc::kStoreStream64);
        } else {
          const size_t slot = (static_cast<size_t>(q_idx) * num_splits + static_cast<size_t>(sp)) *
                                  static_cast<size_t>(n_heads) +
                              static_cast<size_t>(h);
          float* dst_o = partial_o + slot * 256u;
          esimd::block_store<float, 64>(dst_o + 0, a0, xedeek::esimd_lsc::kStoreStream64);
          esimd::block_store<float, 64>(dst_o + 64, a1, xedeek::esimd_lsc::kStoreStream64);
          esimd::block_store<float, 64>(dst_o + 128, a2, xedeek::esimd_lsc::kStoreStream64);
          esimd::block_store<float, 64>(dst_o + 192, a3, xedeek::esimd_lsc::kStoreStream64);
          partial_ml[slot * 2u + 0u] = m_i;
          partial_ml[slot * 2u + 1u] = l_i;
        }
      });
}

// 12. Split-KV reduction for DSA MQA-1 attention (head_dim=256).
inline sycl::event launch_dsa_mqa256_split_reduce(sycl::queue& q, const float* partial_o,
                                                  const float* partial_ml, sycl::half* out,
                                                  int q_len, int n_heads, int num_splits) {
  constexpr int kLocal = 16;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(q_len), static_cast<size_t>(n_heads * kLocal)),
          sycl::range<2>(1, kLocal)),
      [partial_o, partial_ml, out, n_heads, num_splits](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int q_idx = static_cast<int>(item.get_group(0));
        const int h = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));

        float m_max = -1e30f;
        for (int sp = 0; sp < num_splits; ++sp) {
          const size_t slot = (static_cast<size_t>(q_idx) * num_splits + static_cast<size_t>(sp)) *
                                  static_cast<size_t>(n_heads) +
                              static_cast<size_t>(h);
          const float ms = partial_ml[slot * 2u + 0u];
          const float ls = partial_ml[slot * 2u + 1u];
          if (ls > 0.0f && ms > m_max) m_max = ms;
        }

        esimd::simd<float, 16> acc = 0.0f;
        float l_tot = 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) {
          const size_t slot = (static_cast<size_t>(q_idx) * num_splits + static_cast<size_t>(sp)) *
                                  static_cast<size_t>(n_heads) +
                              static_cast<size_t>(h);
          const float ms = partial_ml[slot * 2u + 0u];
          const float ls = partial_ml[slot * 2u + 1u];
          if (ls <= 0.0f) continue;
          const float w = esimd::exp(ms - m_max);
          l_tot += ls * w;
          const auto po =
              esimd::block_load<float, 16>(partial_o + slot * 256u + static_cast<size_t>(lid) * 16u,
                                           xedeek::esimd_lsc::kLoadStream64);
          acc += po * w;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        sycl::half* dst = out +
                          (static_cast<size_t>(q_idx) * n_heads + static_cast<size_t>(h)) * 256u +
                          static_cast<size_t>(lid) * 16u;
        esimd::block_store<sycl::half, 16>(dst, esimd::simd<sycl::half, 16>(acc * inv_l),
                                           xedeek::esimd_lsc::kStoreStream32);
      });
}

}  // namespace

void anchor_nemochonk_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_clamped_relu2_inplace);
  *out++ = reinterpret_cast<void (*)()>(&launch_wide_res_init);
  *out++ = reinterpret_cast<void (*)()>(&launch_wide_res_read_rmsnorm);
  *out++ = reinterpret_cast<void (*)()>(&launch_wide_res_write);
  *out++ = reinterpret_cast<void (*)()>(&launch_nemochonk_router_topk);
  *out++ = reinterpret_cast<void (*)()>(&launch_gdp_step);
  *out++ = reinterpret_cast<void (*)()>(&launch_layernorm_f16);
  *out++ = reinterpret_cast<void (*)()>(&launch_dsa_kv_scatter);
  *out++ = reinterpret_cast<void (*)()>(&launch_dsa_indexer_scores);
  *out++ = reinterpret_cast<void (*)()>(&launch_dsa_radix_topk);
  *out++ = reinterpret_cast<void (*)()>(&launch_dsa_mqa256_fwd);
  *out++ = reinterpret_cast<void (*)()>(&launch_dsa_mqa256_split_reduce);
}

}  // namespace xedeek::kernels
