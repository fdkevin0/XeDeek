//! Typed, zero-disk HuggingFace Safetensors weight loaders and packers.
//!
//! Supports metadata-only Pass-1 probes (`probe_*_dtype`) and layer-by-layer streaming Pass-2
//! loaders (`load_*`) parallelized across CPU cores via `rayon`.

pub(crate) use crate::load_extras::{
    extract_pruned_lm_head_from_safetensors, quantize_q8_g64_block,
};
pub use crate::load_extras::{
    load_dynamic_hc, load_mla_kv_b_proj, load_ple_meta, pack_w_uk_t_q8_g64, MlaKvBProjPacked,
};
pub use crate::load_linear::{
    concat_packed_linears, load_deinterleaved_q_gate, load_fused_gate_up, load_fused_qkv,
    load_linear, pack_f32_linear,
};
pub(crate) use crate::load_linear::{load_deinterleaved_q_gate_inner, load_linear_with_fallback};
pub(crate) use crate::load_moe::{assemble_expert_bank_nvfp4, concat_u32_and, par_collect_experts};
pub use crate::load_moe::{
    load_moe_experts_layer, load_moe_experts_layer_with_mone, load_relu2_moe_experts_layer,
};
pub(crate) use crate::load_probe::probe_linear_dims;
pub use crate::load_probe::{
    probe_expert_dtypes, probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype,
    probe_relu2_expert_dtypes,
};
pub use crate::load_tensor::{
    f32_slice_to_f16_bits, load_conv1d_tap_major_f32, load_norm_f32, load_tensor_f16_bytes,
};
pub use crate::load_types::{PackedExpertBank, PackedLinear};
pub use crate::mone::{
    require_packed_experts, require_packed_experts_from, require_packed_experts_with_mone,
};
pub use crate::quant_ext::{DynamicHcPacked, PleMetaPacked};
