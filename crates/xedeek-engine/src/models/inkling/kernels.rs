//! Level Zero `.zebin` kernel dispatch wrappers for Inkling-2-Mini Target attention,
//! depth-norm, cross-pass controller, MoE, LM head softcap/argmax, and SConv ops (`KernelUnit::LoopOps`).

use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_l0::{ensure_l0_arg, launch_args, ComputeSink, KernelCatalog, KernelUnit, L0Result};

use crate::kernels::find_esimd_kernel;

pub(crate) const INKLING_HIDDEN: i32 = 2304;
pub(crate) const INKLING_CROSS_PASS_RANK: i32 = 64;
pub(crate) const INKLING_SCONV_RING_SLOTS: usize = 16;
pub(crate) const INKLING_ATTNRES_MAX_BLOCKS: usize = 5;

/// Arguments for [`inkling_depth_norm`].
#[derive(Clone, Copy, Default)]
pub struct DepthNormArgs {
    pub x: u64,
    pub blocks: Option<u64>,
    pub n_blocks: i32,
    pub queries: Option<u64>,
    pub norm0: Option<u64>,
    pub norm1: Option<u64>,
    pub norm2: Option<u64>,
    pub out0: Option<u64>,
    pub out1: Option<u64>,
    pub out2: Option<u64>,
    pub partial_out: Option<u64>,
    pub n_out: i32,
    pub hidden: i32,
    pub eps: f32,
    pub batch_m: i32,
}

/// Fused RMSNorm -> optional `partial_out` + multi-stream AttnRes depth attention + output RMSNorm.
pub fn inkling_depth_norm<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    a: &DepthNormArgs,
) -> L0Result<()> {
    ensure_l0_arg!(
        a.hidden == INKLING_HIDDEN && (0..=4).contains(&a.n_blocks) && a.n_out > 0 && a.batch_m > 0,
        "inkling_depth_norm invalid dims: hidden={}, n_blocks={}, n_out={}, m={}",
        a.hidden,
        a.n_blocks,
        a.n_out,
        a.batch_m
    );
    let tag = if a.batch_m == 1 {
        "integral_constantIbLb0EEE"
    } else {
        "integral_constantIbLb1EEE"
    };
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_depth_norm", tag],
    )?;
    let args = launch_args![
        i32: a.n_out, i32: a.hidden, opt: a.norm0, opt: a.norm1, opt: a.norm2,
        opt: a.out0, opt: a.out1, opt: a.out2, ptr: a.x, opt: a.blocks, opt: a.partial_out,
        opt: a.queries, i32: a.n_blocks, u64: (a.batch_m as u64) * (a.hidden as u64),
        f32: 1.0f32 / (a.hidden as f32), f32: a.eps, f32: 1.0f32 / (a.hidden as f32).sqrt(),
    ];
    sink.exec_2d(kernel, (36, 1), (1, (a.batch_m * a.n_out) as u32), &args)
}

/// Arguments for [`inkling_controller_v2`].
#[derive(Clone, Copy, Default)]
pub struct ControllerV2Args {
    pub x0: u64,
    pub x1: Option<u64>,
    pub x2: Option<u64>,
    pub saved: u64,
    pub prior_last: u64,
    pub cp_q0: u64,
    pub cp_q1: Option<u64>,
    pub cp_q2: Option<u64>,
    pub w_down: u64,
    pub w_up_forget: u64,
    pub w_up_gain: u64,
    pub norm0: u64,
    pub norm1: Option<u64>,
    pub norm2: Option<u64>,
    pub out0: u64,
    pub out1: Option<u64>,
    pub out2: Option<u64>,
    pub msg_scratch: u64,
    pub cat_scratch: u64,
    pub d_scratch: u64,
    pub n_streams: i32,
    pub hidden: i32,
    pub eps: f32,
    pub batch_m: i32,
}

/// 4-stage cross-pass controller for loop passes 1..2 (`hidden == 2304`).
pub fn inkling_controller_v2<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    a: &ControllerV2Args,
) -> L0Result<()> {
    ensure_l0_arg!(
        a.hidden == INKLING_HIDDEN && (1..=3).contains(&a.n_streams) && a.batch_m > 0,
        "inkling_controller_v2 invalid dims: hidden={}, n_streams={}, m={}",
        a.hidden,
        a.n_streams,
        a.batch_m
    );
    let (cat_dim, inv_hidden, total_groups) = (
        2 * a.hidden,
        1.0f32 / (a.hidden as f32),
        (a.batch_m * a.n_streams) as u32,
    );
    let k1 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_controller_v2", "nd_itemILi2EEEE_"],
    )?;
    let args1 = launch_args![
        i32: a.n_streams, i32: a.hidden, ptr: a.x0, opt: a.x1, opt: a.x2, ptr: a.cp_q0, opt: a.cp_q1,
        opt: a.cp_q2, ptr: a.saved, ptr: a.prior_last, f32: 1.0f32 / (a.hidden as f32).sqrt(),
        f32: inv_hidden, f32: a.eps, ptr: a.msg_scratch, ptr: a.cat_scratch, i32: cat_dim,
    ];
    sink.exec_2d(k1, (36, 1), (1, total_groups), &args1)?;

    let batched = a.batch_m > 1;
    let tail_tag = if batched {
        "launch_controller_v2_tail_2304ILb1EE"
    } else {
        "launch_controller_v2_tail_2304ILb0EE"
    };
    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[tail_tag, "nd_itemILi2EEEE_"],
    )?;
    let args2 = launch_args![
        if batched => { i32: a.n_streams },
        ptr: a.cat_scratch, i32: cat_dim, ptr: a.w_down, i32: cat_dim / 8, ptr: a.d_scratch,
    ];
    sink.exec_2d(k2, (16, 1), (32, total_groups), &args2)?;

    let k3a = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[tail_tag, "nd_itemILi2EEEE0_"],
    )?;
    let args3a = launch_args![
        i32: a.n_streams, i32: a.hidden, ptr: a.w_up_forget, ptr: a.w_up_gain, ptr: a.d_scratch,
        ptr: a.x0, opt: a.x1, opt: a.x2, ptr: a.out0, opt: a.out1, opt: a.out2, ptr: a.msg_scratch,
    ];
    sink.exec_2d(k3a, (4, 1), ((a.hidden / 32) as u32, total_groups), &args3a)?;

    let k3b = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[tail_tag, "nd_itemILi2EEEE1_"],
    )?;
    let args3b = launch_args![
        if batched => { i32: a.n_streams, i32: a.hidden },
        ptr: a.norm0, opt: a.norm1, opt: a.norm2, ptr: a.out0, opt: a.out1, opt: a.out2,
        f32: inv_hidden, f32: a.eps,
    ];
    sink.exec_2d(k3b, (36, 1), (1, total_groups), &args3b)
}

/// Fused 3-stream W4A16_G128 GEMV for QRGS + K + V.
pub fn inkling_qrgs_kv_w4a16<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    in_q: u64,
    in_k: u64,
    in_v: u64,
    qrgs_w: u64,
    qrgs_s: u64,
    wk_w: u64,
    wk_s: u64,
    wv_w: u64,
    wv_s: u64,
    qrgs_out: u64,
    k_out: u64,
    v_out: u64,
    qrgs_rows: i32,
    kv_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_qrgs_kv_w4a16"],
    )?;
    let (qrgs_tiles, kv_tiles) = (qrgs_rows / 16, kv_dim / 16);
    let total_tiles = qrgs_tiles + 2 * kv_tiles;
    let args = launch_args![
        i32: total_tiles, ptr: in_q, ptr: qrgs_w, ptr: qrgs_s, ptr: qrgs_out, i32: qrgs_tiles,
        i32: kv_tiles, ptr: in_k, ptr: wk_w, ptr: wk_s, ptr: k_out, ptr: in_v, ptr: wv_w,
        ptr: wv_s, ptr: v_out, i32: hidden / 128,
    ];
    sink.exec_1d(kernel, 12, ((total_tiles + 3) / 4) as u32, &args)
}

/// Arguments for [`inkling_attn_prep_store_q8`].
#[derive(Clone, Copy)]
pub struct AttnPrepStoreQ8Args {
    pub qrgs: u64,
    pub k_proj: u64,
    pub v_proj: u64,
    pub in_k: Option<u64>,
    pub in_v: Option<u64>,
    pub k_sconv_w: u64,
    pub v_sconv_w: u64,
    pub k_sconv_proj: Option<u64>,
    pub v_sconv_proj: Option<u64>,
    pub k_ring: u64,
    pub v_ring: u64,
    pub q_clip_scale: u64,
    pub rel_clip_scale: u64,
    pub k_cache: u64,
    pub k_scales: u64,
    pub v_cache: u64,
    pub v_scales: u64,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub d_rel: i32,
    pub hidden: i32,
    pub max_kv_slots: i32,
    pub is_global: bool,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub eps: f32,
    pub pos_imm: i32,
    pub pos_dev: Option<u64>,
}

/// Fused Q/R L2-clip*tau + K/V sconv4 + K L2-clip + V RMSNorm + `Q8_0` KV store.
pub fn inkling_attn_prep_store_q8<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    a: &AttnPrepStoreQ8Args,
) -> L0Result<()> {
    let tag = if a.is_global {
        "launch_inkling_attn_prep_store_q8_implILb1EE"
    } else {
        "launch_inkling_attn_prep_store_q8_implILb0EE"
    };
    let kernel = find_esimd_kernel(catalog, KernelUnit::LoopOps, &[tag])?;
    let r_wgs = (a.num_heads + 3) / 4;
    let total_wgs = (a.num_heads + r_wgs + 2 * a.num_kv_heads) as u32;
    let args = launch_args![
        opt: a.pos_dev, i32: a.pos_imm, i32: a.num_heads, i32: a.head_dim, ptr: a.qrgs,
        ptr: a.q_clip_scale, f32: a.qk_clip, i32: r_wgs, i32: a.d_rel, i32: a.num_heads * a.head_dim,
        ptr: a.rel_clip_scale, f32: a.rel_clip, i32: a.num_kv_heads, ptr: a.k_proj, ptr: a.v_proj,
        ptr: a.k_sconv_w, ptr: a.v_sconv_w, opt: a.k_sconv_proj, opt: a.v_sconv_proj, opt: a.in_k,
        opt: a.in_v, ptr: a.k_ring, ptr: a.v_ring, ptr: a.k_cache, ptr: a.v_cache, ptr: a.k_scales,
        ptr: a.v_scales, if a.is_global => { i32: a.hidden },
        i32: a.num_kv_heads * a.head_dim, f32: a.eps, i32: a.max_kv_slots,
    ];
    sink.exec_2d(kernel, (4, 1), (1, total_wgs), &args)
}

/// Fused O-projection W4A16_G128 GEMV + post-attention static 4-tap sconv + optional residual add.
pub fn inkling_o_proj_sconv_res<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    o_w: u64,
    o_s: u64,
    w_static: u64,
    ring: u64,
    res_in: Option<u64>,
    out: u64,
    hidden: i32,
    q_dim: i32,
    pos_imm: i32,
    pos_dev: Option<u64>,
) -> L0Result<()> {
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_o_proj_sconv_res"],
    )?;
    let num_n_tiles = hidden / 16;
    let args = launch_args![
        i32: q_dim / 128, i32: num_n_tiles, ptr: o_w, ptr: o_s, ptr: x, opt: pos_dev,
        i32: pos_imm, ptr: ring, i32: hidden, ptr: w_static, opt: res_in, ptr: out,
    ];
    sink.exec_1d(kernel, 12, ((num_n_tiles + 1) / 2) as u32, &args)
}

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
    ensure_l0_arg!(
        (hidden % 256) == 0 && num_experts == 128 && top_k == 8 && batch_m > 0,
        "inkling_moe_router_topk invalid dims: E={num_experts}, H={hidden}, top_k={top_k}, m={batch_m}"
    );
    let num_wgs = (num_experts + 3) / 4;
    let batched = batch_m > 1;
    let k1_tag = if batched {
        "integral_constantIbLb1EEE"
    } else {
        "integral_constantIbLb0EEE"
    };
    let k1 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_moe_router_topk", k1_tag],
    )?;
    let args1 = launch_args![
        if batched => { i32: num_wgs },
        ptr: x, i32: hidden, i32: num_experts, ptr: router_weight, i32: hidden / 4, ptr: logits_scratch,
    ];
    sink.exec_1d(k1, 16, (batch_m * num_wgs) as u32, &args1)?;

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_moe_router_topk", "nd_itemILi1EEEE0_"],
    )?;
    let args2 = launch_args![
        ptr: logits_scratch, opt: router_bias, f32: top_p, i32: min_k, f32: route_scale,
        ptr: out_expert_ids, ptr: out_expert_weights, opt: k_eff_accum,
    ];
    sink.exec_1d(k2, 1, batch_m as u32, &args2)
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
    let (num_tiles, num_k_groups) = (inter / 16, hidden / 128);
    let total_tiles = num_active * num_tiles;
    let split_k = if total_tiles <= 1024 && num_k_groups >= 8 {
        2
    } else {
        1
    };
    let sym = format!("launch_inkling_moe_gate_up_swiglu_implILi{split_k}EE");
    let kernel = find_esimd_kernel(catalog, KernelUnit::LoopOps, &[&sym])?;
    let schemas = kernel.arg_schemas();
    let args = launch_args![
        i32: num_tiles, i32: total_tiles, ptr: active_expert_ids, i32: num_k_groups, ptr: experts_qw,
        u64s(schemas): W4A16G128Spec::qweight_u32_count((2 * inter) as usize, hidden as usize) as u64,
        ptr: experts_sc,
        u64s(schemas): W4A16G128Spec::scale_f16_count((2 * inter) as usize, hidden as usize) as u64,
        ptr: x, f32: gate_cap, f32: up_cap, ptr: out_mid, i32: inter,
    ];
    sink.exec_1d(
        kernel,
        (8 * split_k) as u32,
        ((total_tiles + 7) / 8) as u32,
        &args,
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
    let args = launch_args![
        i32: num_n_tiles, i32: inter / 128, i32: num_active, ptr: active_expert_ids,
        ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
        u64s(schemas): W4A16G128Spec::qweight_u32_count(hidden as usize, inter as usize) as u64,
        ptr: experts_sc,
        u64s(schemas): W4A16G128Spec::scale_f16_count(hidden as usize, inter as usize) as u64,
        opt: pos_dev, i32: pos_imm, ptr: ring, i32: hidden, ptr: w_static, opt: res_in, ptr: out,
    ];
    sink.exec_1d(kernel, 16, ((num_n_tiles + 1) / 2) as u32, &args)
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
    let (do_softcap, write_f32) = (softcap > 0.0, logits_f32_out.is_some());
    let args1 = launch_args![
        i32: if write_f32 { active_vocab } else { argmax_vocab }, ptr: logits_f16, bool: do_softcap,
        f32: if do_softcap { 1.0f32 / softcap } else { 0.0f32 }, f32: softcap, bool: write_f32,
        opt: logits_f32_out, i32: argmax_vocab, ptr: argmax_vals, ptr: argmax_idxs,
    ];
    sink.exec_1d(k1, 16, 64, &args1)?;
    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE0_"],
    )?;
    let args2 =
        launch_args![ptr: argmax_vals, ptr: argmax_idxs, ptr: out_token, opt: draft_vocab_map];
    sink.exec_1d(k2, 1, 1, &args2)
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
    ensure_l0_arg!(
        hidden > 0 && (hidden % 16) == 0 && batch_m > 0,
        "inkling_sconv_res_batched invalid dims: H={hidden}, m={batch_m}"
    );
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_sconv_res_batched"],
    )?;
    let num_tiles = hidden / 16;
    let args = launch_args![
        i32: num_tiles, opt: pos_dev, i32: pos_imm, ptr: w_static, i32: hidden, ptr: ring,
        i32: batch_m, ptr: cur_in, opt: res_in, ptr: out,
    ];
    sink.exec_1d(kernel, 16, ((num_tiles + 15) / 16) as u32, &args)
}
