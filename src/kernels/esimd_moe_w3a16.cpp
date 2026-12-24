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
                                    launch_moe_w3a16_down_grouped_xmx_stage1,
                                    launch_moe_w3a16_down_reduce_stage2)

}  // namespace

void anchor_moe_w3a16_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<1, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<4, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<8, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<1, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<4, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<8, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_accum_impl<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_accum_impl<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_accum_impl<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_xmx_impl<false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_xmx_impl<true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<1, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<4, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<8, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<1, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<4, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<8, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_xmx_stage1);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_stage1<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_stage1<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_stage1<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_reduce_stage2);
}

}  // namespace xedeek::kernels::moe_slots_v1_abi
