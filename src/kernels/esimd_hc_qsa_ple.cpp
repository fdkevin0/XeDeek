// Umbrella compilation unit for Hyper-Connections, DHC-4, MoE router,
// QSA indexer, and Layer-1 PLE ESIMD kernels.

#include "kernels/esimd_dhc_fused.hpp"
#include "kernels/esimd_hc.hpp"
#include "kernels/esimd_moe_router.hpp"
#include "kernels/esimd_ple.hpp"
#include "kernels/esimd_qsa_indexer.hpp"

namespace xedeek {

void anchor_hc_qsa_ple_kernels(void (**out)()) {
  anchor_fns(out, &launch_hc_input_mix_impl<32, 16>, &launch_hc_block_inject_impl<32, 16>,
             &launch_hc_dual_block_inject_impl<64, 8>, &launch_hc_dual_block_inject_impl<32, 16>);
  for_each_c<1, 4>([&](auto m) {
    anchor_fns(out, &launch_moe_router_stage1_with_shared_gu_impl<m>,
               &launch_gdn_ab_proj_f16_impl<m, 16>, &launch_gdn_ab_proj_f16_impl<m, 40>);
  });
  for_each_c<1, 4, 8>([&](auto m) {
    anchor_fns(out, &launch_moe_router_512_topk_stage1_impl<m>,
               &launch_dhc4_fused_norm_down_silu_rows<m, 8>,
               &launch_dhc4_fused_norm_down_silu_rows<m, 10>,
               &launch_dhc4_q8_fused_norm_down_silu_rows<m, 8>,
               &launch_dhc4_q8_fused_norm_down_silu_rows<m, 10>);
    for_each_c<1, 3>([&](auto sk) {
      anchor_fns(out, &launch_dhc4_fused_up_gated_mix_impl<m, sk>,
                 &launch_dhc4_q8_fused_up_gated_mix_impl<m, sk>);
    });
  });
}

}  // namespace xedeek
