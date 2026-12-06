//! Level Zero `.zebin` kernel dispatch wrappers for Inkling-2-Mini Target attention,
//! depth-norm, cross-pass controller, and SConv ops (`KernelUnit::LoopOps` & `SwaAttn`).

use xedeek_l0::{
    ComputeSink, GroupCount, GroupSize, KernelCatalog, KernelUnit, L0Error, L0Result, LaunchArgs,
    SwaAttnParams,
};

use crate::kernels::find_esimd_kernel;

pub(crate) const INKLING_HIDDEN: i32 = 2304;
pub(crate) const INKLING_CROSS_PASS_RANK: i32 = 64;
pub(crate) const INKLING_SCONV_RING_SLOTS: usize = 16;
pub(crate) const INKLING_ATTNRES_MAX_BLOCKS: usize = 5;

pub use super::kernels_moe::{
    inkling_f16_softcap_argmax, inkling_moe_down_sconv_res, inkling_moe_gate_up_swiglu,
    inkling_moe_router_topk, inkling_sconv_res_batched,
};

/// Arguments for [`inkling_depth_norm`].
#[derive(Clone, Copy)]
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
    if a.hidden != INKLING_HIDDEN
        || !(0..=4).contains(&a.n_blocks)
        || a.n_out <= 0
        || a.batch_m <= 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "inkling_depth_norm invalid dims: hidden={}, n_blocks={}, n_out={}, m={}",
            a.hidden, a.n_blocks, a.n_out, a.batch_m
        )));
    }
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
    let inv_hidden = 1.0f32 / (a.hidden as f32);
    let inv_sqrt_hidden = 1.0f32 / (a.hidden as f32).sqrt();
    let blk_stride = (a.batch_m as u64) * (a.hidden as u64);

    let args = LaunchArgs::new()
        .scalar_i32(a.n_out)
        .scalar_i32(a.hidden)
        .device_addr(a.norm0.unwrap_or(0))
        .device_addr(a.norm1.unwrap_or(0))
        .device_addr(a.norm2.unwrap_or(0))
        .device_addr(a.out0.unwrap_or(0))
        .device_addr(a.out1.unwrap_or(0))
        .device_addr(a.out2.unwrap_or(0))
        .device_addr(a.x)
        .device_addr(a.blocks.unwrap_or(0))
        .device_addr(a.partial_out.unwrap_or(0))
        .device_addr(a.queries.unwrap_or(0))
        .scalar_i32(a.n_blocks)
        .scalar_u64(blk_stride)
        .scalar_f32(inv_hidden)
        .scalar_f32(a.eps)
        .scalar_f32(inv_sqrt_hidden);

    sink.launch_kernel(
        kernel,
        GroupSize::new(36, 1, 1),
        GroupCount::new(1, (a.batch_m * a.n_out) as u32, 1),
        &args,
        None,
        &[],
    )
}

/// Arguments for [`inkling_controller_v2`].
#[derive(Clone, Copy)]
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
    if a.hidden != INKLING_HIDDEN || !(1..=3).contains(&a.n_streams) || a.batch_m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "inkling_controller_v2 invalid dims: hidden={}, n_streams={}, m={}",
            a.hidden, a.n_streams, a.batch_m
        )));
    }
    let cat_dim = 2 * a.hidden;
    let inv_hidden = 1.0f32 / (a.hidden as f32);
    let inv_sqrt_hidden = 1.0f32 / (a.hidden as f32).sqrt();
    let total_groups = (a.batch_m * a.n_streams) as u32;

    let k1 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_controller_v2", "nd_itemILi2EEEE_"],
    )?;
    let args1 = LaunchArgs::new()
        .scalar_i32(a.n_streams)
        .scalar_i32(a.hidden)
        .device_addr(a.x0)
        .device_addr(a.x1.unwrap_or(0))
        .device_addr(a.x2.unwrap_or(0))
        .device_addr(a.cp_q0)
        .device_addr(a.cp_q1.unwrap_or(0))
        .device_addr(a.cp_q2.unwrap_or(0))
        .device_addr(a.saved)
        .device_addr(a.prior_last)
        .scalar_f32(inv_sqrt_hidden)
        .scalar_f32(inv_hidden)
        .scalar_f32(a.eps)
        .device_addr(a.msg_scratch)
        .device_addr(a.cat_scratch)
        .scalar_i32(cat_dim);
    sink.launch_kernel(
        k1,
        GroupSize::new(36, 1, 1),
        GroupCount::new(1, total_groups, 1),
        &args1,
        None,
        &[],
    )?;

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
    let mut args2 = LaunchArgs::new();
    if batched {
        args2 = args2.scalar_i32(a.n_streams);
    }
    args2 = args2
        .device_addr(a.cat_scratch)
        .scalar_i32(cat_dim)
        .device_addr(a.w_down)
        .scalar_i32(cat_dim / 8)
        .device_addr(a.d_scratch);
    sink.launch_kernel(
        k2,
        GroupSize::new(16, 1, 1),
        GroupCount::new(32, total_groups, 1),
        &args2,
        None,
        &[],
    )?;

    let k3a = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[tail_tag, "nd_itemILi2EEEE0_"],
    )?;
    let args3a = LaunchArgs::new()
        .scalar_i32(a.n_streams)
        .scalar_i32(a.hidden)
        .device_addr(a.w_up_forget)
        .device_addr(a.w_up_gain)
        .device_addr(a.d_scratch)
        .device_addr(a.x0)
        .device_addr(a.x1.unwrap_or(0))
        .device_addr(a.x2.unwrap_or(0))
        .device_addr(a.out0)
        .device_addr(a.out1.unwrap_or(0))
        .device_addr(a.out2.unwrap_or(0))
        .device_addr(a.msg_scratch);
    sink.launch_kernel(
        k3a,
        GroupSize::new(4, 1, 1),
        GroupCount::new((a.hidden / 32) as u32, total_groups, 1),
        &args3a,
        None,
        &[],
    )?;

    let k3b = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[tail_tag, "nd_itemILi2EEEE1_"],
    )?;
    let mut args3b = LaunchArgs::new();
    if batched {
        args3b = args3b.scalar_i32(a.n_streams).scalar_i32(a.hidden);
    }
    args3b = args3b
        .device_addr(a.norm0)
        .device_addr(a.norm1.unwrap_or(0))
        .device_addr(a.norm2.unwrap_or(0))
        .device_addr(a.out0)
        .device_addr(a.out1.unwrap_or(0))
        .device_addr(a.out2.unwrap_or(0))
        .scalar_f32(inv_hidden)
        .scalar_f32(a.eps);
    sink.launch_kernel(
        k3b,
        GroupSize::new(36, 1, 1),
        GroupCount::new(1, total_groups, 1),
        &args3b,
        None,
        &[],
    )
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
    let qrgs_tiles = qrgs_rows / 16;
    let kv_tiles = kv_dim / 16;
    let total_tiles = qrgs_tiles + 2 * kv_tiles;
    let num_wgs = ((total_tiles + 3) / 4) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(total_tiles)
        .device_addr(in_q)
        .device_addr(qrgs_w)
        .device_addr(qrgs_s)
        .device_addr(qrgs_out)
        .scalar_i32(qrgs_tiles)
        .scalar_i32(kv_tiles)
        .device_addr(in_k)
        .device_addr(wk_w)
        .device_addr(wk_s)
        .device_addr(k_out)
        .device_addr(in_v)
        .device_addr(wv_w)
        .device_addr(wv_s)
        .device_addr(v_out)
        .scalar_i32(hidden / 128);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(12),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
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
    let q_dim = a.num_heads * a.head_dim;
    let kv_dim = a.num_kv_heads * a.head_dim;

    let mut args = LaunchArgs::new()
        .device_addr(a.pos_dev.unwrap_or(0))
        .scalar_i32(a.pos_imm)
        .scalar_i32(a.num_heads)
        .scalar_i32(a.head_dim)
        .device_addr(a.qrgs)
        .device_addr(a.q_clip_scale)
        .scalar_f32(a.qk_clip)
        .scalar_i32(r_wgs)
        .scalar_i32(a.d_rel)
        .scalar_i32(q_dim)
        .device_addr(a.rel_clip_scale)
        .scalar_f32(a.rel_clip)
        .scalar_i32(a.num_kv_heads)
        .device_addr(a.k_proj)
        .device_addr(a.v_proj)
        .device_addr(a.k_sconv_w)
        .device_addr(a.v_sconv_w)
        .device_addr(a.k_sconv_proj.unwrap_or(0))
        .device_addr(a.v_sconv_proj.unwrap_or(0))
        .device_addr(a.in_k.unwrap_or(0))
        .device_addr(a.in_v.unwrap_or(0))
        .device_addr(a.k_ring)
        .device_addr(a.v_ring)
        .device_addr(a.k_cache)
        .device_addr(a.v_cache)
        .device_addr(a.k_scales)
        .device_addr(a.v_scales);
    if a.is_global {
        args = args.scalar_i32(a.hidden);
    }
    args = args
        .scalar_i32(kv_dim)
        .scalar_f32(a.eps)
        .scalar_i32(a.max_kv_slots);

    sink.launch_kernel(
        kernel,
        GroupSize::new(4, 1, 1),
        GroupCount::new(1, total_wgs, 1),
        &args,
        None,
        &[],
    )
}

/// Forwarding helper to [`xedeek_l0::LoopKernels::swa_attn_decode_q8`] (`KernelUnit::SwaAttn`).
pub fn inkling_attn_decode_q8<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_in: u64,
    r_in: Option<u64>,
    gate_in: Option<u64>,
    k_cache: u64,
    k_scales: u64,
    v_cache: u64,
    v_scales: u64,
    rel_logits_proj: Option<u64>,
    sinks: Option<u64>,
    out: u64,
    p: &SwaAttnParams,
) -> L0Result<()> {
    xedeek_l0::LoopKernels::new(catalog).swa_attn_decode_q8(
        sink,
        q_in,
        r_in,
        gate_in,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        None,
        rel_logits_proj,
        None,
        sinks,
        out,
        p,
        None,
        0,
        None,
        &[],
    )
}

/// Forwarding helper to [`xedeek_l0::LoopKernels::swa_attn_verify_q8`] (`KernelUnit::SwaAttn`).
pub fn inkling_attn_verify_q8<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_in: u64,
    r_in: Option<u64>,
    gate_in: Option<u64>,
    k_cache: u64,
    k_scales: u64,
    v_cache: u64,
    v_scales: u64,
    rel_logits_proj: Option<u64>,
    sinks: Option<u64>,
    out: u64,
    p: &SwaAttnParams,
    m: i32,
    qrgs_stride: i32,
) -> L0Result<()> {
    xedeek_l0::LoopKernels::new(catalog).swa_attn_verify_q8(
        sink,
        q_in,
        r_in,
        gate_in,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        None,
        rel_logits_proj,
        None,
        sinks,
        out,
        p,
        m,
        qrgs_stride,
        qrgs_stride,
        qrgs_stride,
        qrgs_stride,
        0,
        None,
        &[],
    )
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
    let num_wgs = ((num_n_tiles + 1) / 2) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(q_dim / 128)
        .scalar_i32(num_n_tiles)
        .device_addr(o_w)
        .device_addr(o_s)
        .device_addr(x)
        .device_addr(pos_dev.unwrap_or(0))
        .scalar_i32(pos_imm)
        .device_addr(ring)
        .scalar_i32(hidden)
        .device_addr(w_static)
        .device_addr(res_in.unwrap_or(0))
        .device_addr(out);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(12),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}
