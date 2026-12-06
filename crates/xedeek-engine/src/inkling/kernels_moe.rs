//! Level Zero `.zebin` kernel dispatch wrappers for Inkling-2-Mini MoE, LM head
//! softcap/argmax, and `M=2..8` verify batched ops (`KernelUnit::LoopOps`).

use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_l0::{
    ComputeSink, GroupCount, GroupSize, KernelCatalog, KernelUnit, L0Error, L0Result, LaunchArgs,
};

use crate::kernels::find_esimd_kernel;
use crate::kernels::push_u64_schema;

/// Inkling-2-Mini MoE sigmoid router + top-k (+ optional dynamic top-p truncation).
pub fn inkling_moe_router_topk<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_weight: u64,
    router_bias: Option<u64>,
    out_expert_ids: u64,
    out_expert_weights: u64,
    num_experts: i32,
    hidden: i32,
    top_k: i32,
    route_scale: f32,
    logits_scratch: u64,
    batch_m: i32,
    top_p: f32,
    min_k: i32,
    k_eff_accum: Option<u64>,
) -> L0Result<()> {
    if (hidden % 256) != 0 || num_experts != 128 || top_k != 8 || batch_m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "inkling_moe_router_topk invalid dims: E={num_experts}, H={hidden}, top_k={top_k}, m={batch_m}"
        )));
    }
    let num_wgs = (num_experts + 3) / 4;
    let k_slice = hidden / 4;
    if batch_m == 1 {
        let k1 = find_esimd_kernel(
            catalog,
            KernelUnit::LoopOps,
            &[
                "launch_inkling_moe_router_topk",
                "integral_constantIbLb0EEE",
            ],
        )?;
        // Capture order in `launch_inkling_moe_router_topk` (`kBatched=false`):
        // `hidden` is referenced in the `kBatched ? ... : x` ternary before `num_experts`.
        let args1 = LaunchArgs::new()
            .device_addr(x)
            .scalar_i32(hidden)
            .scalar_i32(num_experts)
            .device_addr(router_weight)
            .scalar_i32(k_slice)
            .device_addr(logits_scratch);
        sink.launch_kernel(
            k1,
            GroupSize::d1(16),
            GroupCount::d1(num_wgs as u32),
            &args1,
            None,
            &[],
        )?;
    } else {
        let k1 = find_esimd_kernel(
            catalog,
            KernelUnit::LoopOps,
            &[
                "launch_inkling_moe_router_topk",
                "integral_constantIbLb1EEE",
            ],
        )?;
        let args1 = LaunchArgs::new()
            .scalar_i32(num_wgs)
            .device_addr(x)
            .scalar_i32(hidden)
            .scalar_i32(num_experts)
            .device_addr(router_weight)
            .scalar_i32(k_slice)
            .device_addr(logits_scratch);
        sink.launch_kernel(
            k1,
            GroupSize::d1(16),
            GroupCount::d1((batch_m * num_wgs) as u32),
            &args1,
            None,
            &[],
        )?;
    }

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_moe_router_topk", "nd_itemILi1EEEE0_"],
    )?;
    let args2 = LaunchArgs::new()
        .device_addr(logits_scratch)
        .device_addr(router_bias.unwrap_or(0))
        .scalar_f32(top_p)
        .scalar_i32(min_k)
        .scalar_f32(route_scale)
        .device_addr(out_expert_ids)
        .device_addr(out_expert_weights)
        .device_addr(k_eff_accum.unwrap_or(0));
    sink.launch_kernel(
        k2,
        GroupSize::d1(1),
        GroupCount::d1(batch_m as u32),
        &args2,
        None,
        &[],
    )
}

/// MoE active-expert Gate+Up+softcapped SwiGLU (`M=1`).
pub fn inkling_moe_gate_up_swiglu<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    experts_qw: u64,
    experts_sc: u64,
    active_expert_ids: u64,
    out_mid: u64,
    num_active: i32,
    inter: i32,
    hidden: i32,
    gate_cap: f32,
    up_cap: f32,
) -> L0Result<()> {
    let num_tiles = inter / 16;
    let total_tiles = num_active * num_tiles;
    let num_k_groups = hidden / 128;
    let split_k = if total_tiles <= 1024 && num_k_groups >= 8 {
        2
    } else {
        1
    };
    let sym = format!("launch_inkling_moe_gate_up_swiglu_implILi{split_k}EE");
    let kernel = find_esimd_kernel(catalog, KernelUnit::LoopOps, &[&sym])?;
    let schemas = kernel.arg_schemas();
    let local = (8 * split_k) as u32;
    let num_wgs = ((total_tiles + 7) / 8) as u32;
    let qw_stride = W4A16G128Spec::qweight_u32_count((2 * inter) as usize, hidden as usize) as u64;
    let sc_stride = W4A16G128Spec::scale_f16_count((2 * inter) as usize, hidden as usize) as u64;

    let mut args = LaunchArgs::new()
        .scalar_i32(num_tiles)
        .scalar_i32(total_tiles)
        .device_addr(active_expert_ids)
        .scalar_i32(num_k_groups)
        .device_addr(experts_qw);
    args = push_u64_schema(args, schemas, 5, qw_stride).device_addr(experts_sc);
    args = push_u64_schema(args, schemas, 7, sc_stride)
        .device_addr(x)
        .scalar_f32(gate_cap)
        .scalar_f32(up_cap)
        .device_addr(out_mid)
        .scalar_i32(inter);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(local),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}

/// Fused MoE active-expert down-proj + post-MLP static 4-tap sconv + residual add.
pub fn inkling_moe_down_sconv_res<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_mid: u64,
    experts_qw: u64,
    experts_sc: u64,
    active_expert_ids: u64,
    active_expert_weights: u64,
    w_static: u64,
    ring: u64,
    res_in: Option<u64>,
    out: u64,
    num_active: i32,
    hidden: i32,
    inter: i32,
    pos_imm: i32,
    pos_dev: Option<u64>,
) -> L0Result<()> {
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_moe_down_sconv_res"],
    )?;
    let schemas = kernel.arg_schemas();
    let num_n_tiles = hidden / 16;
    let num_wgs = ((num_n_tiles + 1) / 2) as u32;
    let num_k_groups = inter / 128;
    let qw_stride = W4A16G128Spec::qweight_u32_count(hidden as usize, inter as usize) as u64;
    let sc_stride = W4A16G128Spec::scale_f16_count(hidden as usize, inter as usize) as u64;

    let mut args = LaunchArgs::new()
        .scalar_i32(num_n_tiles)
        .scalar_i32(num_k_groups)
        .scalar_i32(num_active)
        .device_addr(active_expert_ids)
        .device_addr(active_expert_weights)
        .device_addr(x_mid)
        .scalar_i32(inter)
        .device_addr(experts_qw);
    args = push_u64_schema(args, schemas, 8, qw_stride).device_addr(experts_sc);
    args = push_u64_schema(args, schemas, 10, sc_stride)
        .device_addr(pos_dev.unwrap_or(0))
        .scalar_i32(pos_imm)
        .device_addr(ring)
        .scalar_i32(hidden)
        .device_addr(w_static)
        .device_addr(res_in.unwrap_or(0))
        .device_addr(out);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}

/// Fused FP16 logits -> optional softcapped FP32 write + exact 2-stage GPU argmax.
pub fn inkling_f16_softcap_argmax<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    logits_f16: u64,
    logits_f32_out: Option<u64>,
    out_token: u64,
    draft_vocab_map: Option<u64>,
    argmax_vals: u64,
    argmax_idxs: u64,
    active_vocab: i32,
    argmax_vocab: i32,
    softcap: f32,
) -> L0Result<()> {
    let k1 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE_"],
    )?;
    let do_softcap = softcap > 0.0;
    let inv_cap = if do_softcap { 1.0f32 / softcap } else { 0.0f32 };
    let write_f32 = logits_f32_out.is_some();
    let total_elems = if write_f32 {
        active_vocab
    } else {
        argmax_vocab
    };

    let args1 = LaunchArgs::new()
        .scalar_i32(total_elems)
        .device_addr(logits_f16)
        .scalar_bool(do_softcap)
        .scalar_f32(inv_cap)
        .scalar_f32(softcap)
        .scalar_bool(write_f32)
        .device_addr(logits_f32_out.unwrap_or(0))
        .scalar_i32(argmax_vocab)
        .device_addr(argmax_vals)
        .device_addr(argmax_idxs);
    sink.launch_kernel(k1, GroupSize::d1(16), GroupCount::d1(64), &args1, None, &[])?;

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE0_"],
    )?;
    let args2 = LaunchArgs::new()
        .device_addr(argmax_vals)
        .device_addr(argmax_idxs)
        .device_addr(out_token)
        .device_addr(draft_vocab_map.unwrap_or(0));
    sink.launch_kernel(k2, GroupSize::d1(1), GroupCount::d1(1), &args2, None, &[])
}

/// Standalone GPU static 4-tap `sconv` + optional residual add for batched `[batch_m, hidden]` FP16.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
)]
pub fn inkling_sconv_res_batched<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cur_in: u64,
    w_static: u64,
    ring: u64,
    res_in: Option<u64>,
    out: u64,
    hidden: i32,
    batch_m: i32,
    pos_imm: i32,
    pos_dev: Option<u64>,
) -> L0Result<()> {
    if hidden <= 0 || (hidden % 16) != 0 || batch_m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "inkling_sconv_res_batched invalid dims: H={hidden}, m={batch_m}"
        )));
    }
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_sconv_res_batched"],
    )?;
    let num_tiles = hidden / 16;
    let num_wgs = ((num_tiles + 15) / 16) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(num_tiles)
        .device_addr(pos_dev.unwrap_or(0))
        .scalar_i32(pos_imm)
        .device_addr(w_static)
        .scalar_i32(hidden)
        .device_addr(ring)
        .scalar_i32(batch_m)
        .device_addr(cur_in)
        .device_addr(res_in.unwrap_or(0))
        .device_addr(out);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}
