// Umbrella compilation unit for Inkling-2-Mini looped-depth, AttnRes, MoE,
// and DSpark MTP drafter ESIMD kernels.

#include "kernels/esimd_dspark.hpp"
#include "kernels/esimd_loop_attnres.hpp"
#include "kernels/esimd_loop_moe.hpp"

namespace xedeek::kernels {

void anchor_loop_ops_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_inkling_attn_prep_store_q8_impl<true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_inkling_attn_prep_store_q8_impl<false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_inkling_moe_gate_up_swiglu_impl<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_inkling_moe_gate_up_swiglu_impl<2>);
}

}  // namespace xedeek::kernels
