#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

sycl::event launch_w4a16_gemv_splitk(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const sycl::half* scales, sycl::half* y, int n, int k,
                                     int split_k, const sycl::half* residual_add = nullptr);

template <int M_TILE>
sycl::event launch_w4a16_dpas_verify(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const sycl::half* scales, sycl::half* y, int n, int k,
                                     int split_k, const sycl::half* residual_add = nullptr);

extern template sycl::event launch_w4a16_dpas_verify<2>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);
extern template sycl::event launch_w4a16_dpas_verify<3>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);
extern template sycl::event launch_w4a16_dpas_verify<4>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);
extern template sycl::event launch_w4a16_dpas_verify<5>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);
extern template sycl::event launch_w4a16_dpas_verify<6>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);
extern template sycl::event launch_w4a16_dpas_verify<7>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);
extern template sycl::event launch_w4a16_dpas_verify<8>(sycl::queue&, const sycl::half*,
                                                        const uint32_t*, const sycl::half*,
                                                        sycl::half*, int, int, int,
                                                        const sycl::half*);

sycl::event launch_w4a16_linear(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                const sycl::half* scales, sycl::half* y, int m, int n, int k,
                                const sycl::half* residual_add = nullptr);

sycl::event launch_w4a16_linear_split(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                      const sycl::half* scales, sycl::half* y0, int n0,
                                      sycl::half* y1, int n1, sycl::half* y2, int n2, int m, int k);

// W4A16_G128 linear projection with fused 4-stream HC post-injection epilogue
// for M in {1..4}: x_hc[r, s, :] += hc_post[r * hc_post_stride + s] * (x * W^T)[r, :].
// Pass hc_post_stride = 4 for dynamic per-token hc_post[m, 4] or 0 for static hc_post[4].
sycl::event launch_w4a16_linear_hc_inject(sycl::queue& q, const sycl::half* x,
                                          const uint32_t* qweight, const sycl::half* scales,
                                          sycl::half* x_hc, const float* hc_post,
                                          int hc_post_stride, int m, int n, int k);

sycl::event launch_fused_w4a16_gate_up_silu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* qw_interleaved,
                                            const sycl::half* sc_interleaved, sycl::half* out_mid,
                                            int m, int inter, int hidden);

}  // namespace xedeek::kernels
