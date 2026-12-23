// Umbrella compilation unit for Hyper-Connections, DHC-4, MoE router,
// QSA indexer, and Layer-1 PLE ESIMD kernels.

#include "kernels/esimd_dhc_fused.hpp"
#include "kernels/esimd_hc.hpp"
#include "kernels/esimd_moe_router.hpp"
#include "kernels/esimd_ple.hpp"
#include "kernels/esimd_qsa_indexer.hpp"

namespace xedeek {

namespace {

template <int V, int L>
void anchor_hc_dual(void (**&out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_hc_dual_block_inject_impl<V, L, false, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_hc_dual_block_inject_impl<V, L, false, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_hc_dual_block_inject_impl<V, L, true, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_hc_dual_block_inject_impl<V, L, true, true>);
}

template <int... Ms>
void anchor_hc_m4(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_moe_router_stage1_with_shared_gu_impl<Ms>)), ...);
}

template <int... Ms>
void anchor_hc_m8(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_gdn_ab_proj_f16_impl<Ms, 16>),
    *out++ = reinterpret_cast<void (*)()>(&launch_gdn_ab_proj_f16_impl<Ms, 40>),
    *out++ = reinterpret_cast<void (*)()>(&launch_moe_router_512_topk_impl<Ms>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_fused_norm_down_silu_rows<Ms, 8>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_fused_norm_down_silu_rows<Ms, 10>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_q8_fused_norm_down_silu_rows<Ms, 8>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_q8_fused_norm_down_silu_rows<Ms, 10>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_fused_up_gated_mix_impl<Ms, 1>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_fused_up_gated_mix_impl<Ms, 2>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_fused_up_gated_mix_impl<Ms, 3>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_q8_fused_up_gated_mix_impl<Ms, 1>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_q8_fused_up_gated_mix_impl<Ms, 2>),
    *out++ = reinterpret_cast<void (*)()>(&launch_dhc4_q8_fused_up_gated_mix_impl<Ms, 3>)),
   ...);
}

}  // namespace

void anchor_hc_qsa_ple_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_hc_input_mix_impl<32, 16>);
  *out++ = reinterpret_cast<void (*)()>(&launch_hc_block_inject_impl<32, 16>);
  anchor_hc_dual<64, 8>(out);
  anchor_hc_dual<32, 16>(out);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_router_512_topk_mb_stage2_meta_impl<3>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_router_512_topk_mb_stage2_meta_impl<4>);
  anchor_hc_m4<1, 2, 3, 4>(out);
  anchor_hc_m8<1, 2, 3, 4, 5, 6, 7, 8>(out);
}

}  // namespace xedeek
