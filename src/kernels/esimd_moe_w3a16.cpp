#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_dispatch.hpp"

namespace xedeek::kernels::moe_slots_v1_abi {

using namespace moe_detail;

namespace {

XEDEEK_DEFINE_MOE_M1_LAUNCHERS(W3A16MoeTrait, launch_moe_w3a16_gate_up_swiglu_impl,
                               launch_moe_w3a16_down_accum_impl)

XEDEEK_DEFINE_MOE_GROUPED_LAUNCHERS(W3A16MoeTrait, launch_moe_w3a16_gate_up_swiglu_grouped_impl,
                                    launch_moe_w3a16_gate_up_swiglu_xmx_impl,
                                    launch_moe_w3a16_down_grouped_stage1,
                                    launch_moe_w3a16_down_grouped_xmx_stage1)

}  // namespace

void anchor_moe_w3a16_kernels(void (**out)()) {
  for_each_c<1, 8>([&](auto sk) {
    anchor_fns(out, &launch_moe_w3a16_gate_up_swiglu_impl<sk>,
               &launch_moe_w3a16_gate_up_swiglu_grouped_impl<sk>);
  });
  for_each_c<1, 2>([&](auto sk) { anchor_fns(out, &launch_moe_w3a16_down_accum_impl<sk>); });
  for_each_c<1, 4>([&](auto sk) { anchor_fns(out, &launch_moe_w3a16_down_grouped_stage1<sk>); });
  anchor_fns(out, &launch_moe_w3a16_gate_up_swiglu_xmx_impl,
             &launch_moe_w3a16_down_grouped_xmx_stage1);
}

}  // namespace xedeek::kernels::moe_slots_v1_abi
