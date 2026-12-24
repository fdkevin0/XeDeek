//! Flash-Next model-specific kernel dispatch wrappers and shared kernel re-exports.

use xedeek_l0::{
    dispatch_kernel, ensure_l0_arg, ComputeSink, DeviceArena, HotKernel, ImmediateList,
    KernelCatalog, L0Result, W4a16Kernels,
};

use crate::causal_target::DevSlice;
use crate::flash_next::model_types::{GdnLayerDeviceWeights, QsaLayerDeviceWeights};
pub use crate::kernels::{
    fused_w4a16_gate_up_silu, gdn_ab_proj_f16, gdn_chunked_prefill, gqa_prefill_256,
    moe_down_grouped_accum, moe_gate_up_swiglu_grouped, moe_router_512_topk_mb_with_batch_meta,
    moe_router_512_topk_prefill, moe_router_512_topk_with_hot_pack, moe_w3a16_down_accum,
    moe_w4a16_down_grouped_accum_hc_inject, moe_w4a16_gate_up_swiglu, SharedGuFusedArgs,
};
use crate::linear_dispatch::{
    dispatch_linear_f16, dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena, LinearWeight, WeightQuant,
};
pub use crate::lm_head::{f16_to_f32, q8_lm_head};

#[inline]
fn check_hc_dims(name: &str, h: i32, m: i32) -> L0Result<()> {
    ensure_l0_arg!(
        h > 0 && (h % 32) == 0 && m > 0,
        "{name} invalid dims: hidden={h}, m={m}"
    );
    Ok(())
}

#[inline]
fn chunk_grid(chunks: i32, local: i32, m: i32) -> ((u32, u32), (u32, u32)) {
    (
        (local as u32, 1),
        (((chunks + local - 1) / local) as u32, m as u32),
    )
}

/// Dispatches 4-stream Hyper-Connections input aggregation (`hc_count == 4`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat HC-4 input-mix kernel launch operands"
)]
pub fn hc_input_mix<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_hc: u64,
    h_pre: u64,
    x_in: u64,
    hidden: i32,
    m: i32,
    h_res: Option<u64>,
    x_hc_out: Option<u64>,
) -> L0Result<()> {
    check_hc_dims("hc_input_mix", hidden, m)?;
    let (nc, hr) = (hidden / 32, h_res.is_some() && x_hc_out.is_some());
    let (l, g) = chunk_grid(nc, 16, m);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::HcInputMix, 2d(l, g),
        [i32: nc, i32: hidden, ptr: x_hc, ptr: h_pre, ptr: x_in, bool: hr, opt: h_res, opt: x_hc_out]
    )
}

/// Dispatches 4-stream Hyper-Connections block residual injection (`hc_count == 4`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat HC-4 block-inject kernel launch operands"
)]
pub fn hc_block_inject<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_hc: u64,
    block_out: u64,
    h_post: u64,
    x_hc_out: u64,
    hidden: i32,
    m: i32,
    h_res: Option<u64>,
) -> L0Result<()> {
    check_hc_dims("hc_block_inject", hidden, m)?;
    let nc = hidden / 32;
    let (l, g) = chunk_grid(nc, 16, m);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::HcBlockInject, 2d(l, g),
        [i32: nc, i32: hidden, ptr: block_out, ptr: h_post, ptr: x_hc, ptr: x_hc_out,
         bool: h_res.is_some(), opt: h_res]
    )
}

/// Fused single-pass dual block + optional residual HC-4 injection.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat dual-block HC-4 inject kernel launch operands"
)]
pub fn hc_dual_block_inject_with_residual<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_hc: u64,
    out_a: u64,
    h_post_a: u64,
    out_b: Option<u64>,
    h_post_b: Option<u64>,
    x_hc_out: u64,
    hidden: i32,
    m: i32,
    y_cpu: Option<u64>,
) -> L0Result<()> {
    check_hc_dims("hc_dual_block_inject_with_residual", hidden, m)?;
    ensure_l0_arg!(
        out_b.is_some() == h_post_b.is_some(),
        "hc_dual_block_inject_with_residual invalid b"
    );
    let (has_res, has_b, chunk64) = (y_cpu.is_some(), out_b.is_some(), (hidden % 64) == 0);
    let (chunk, local) = if chunk64 { (64, 8) } else { (32, 16) };
    let nc = hidden / chunk;
    let (l, g) = chunk_grid(nc, local, m);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::HcDualBlockInject { chunk64, has_res, has_b }, 2d(l, g),
        [i32: nc, i32: hidden, ptr: out_a,
         if has_res => { opt: y_cpu },
         ptr: h_post_a, ptr: x_hc, ptr: x_hc_out,
         if has_b => { opt: out_b, opt: h_post_b }]
    )
}

/// Fused Dynamic HC-4 4-stream RMSNorm + optional FP16 `inject_w` post-scale.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Dynamic HC-4 RMSNorm kernel launch operands"
)]
pub fn dhc_4stream_rmsnorm_inject_post<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_hc: u64,
    hc_norm_w: u64,
    inject_w_f16: Option<u64>,
    out_normed: u64,
    out_post: Option<u64>,
    hidden: i32,
    eps: f32,
    m: i32,
) -> L0Result<()> {
    check_hc_dims("dhc_4stream_rmsnorm_inject_post", hidden, m)?;
    let hp = inject_w_f16.is_some() && out_post.is_some();
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::Dhc4StreamRmsnormInjectPost, 2d((32, 1), (1, m as u32)),
        [i32: hidden, ptr: x_hc, ptr: hc_norm_w, ptr: out_normed, f32: 1.0 / (hidden as f32),
         f32: eps, i32: 4 * hidden, bool: hp, opt: inject_w_f16, opt: out_post]
    )
}

/// Applies `SiLU(0.25 * x)` and pads `[M, lowrank]` to `[M, up_k_pad]`.
pub fn dhc_silu_pad<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    hc_mid: u64,
    hc_mid_pad: u64,
    lowrank: i32,
    up_k_pad: i32,
    m: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        lowrank >= 0 && up_k_pad > 0 && lowrank <= up_k_pad && (up_k_pad % 16) == 0 && m > 0,
        "dhc_silu_pad invalid dims: lowrank={lowrank}, up_k_pad={up_k_pad}, m={m}"
    );
    let nc = up_k_pad / 16;
    let (l, g) = chunk_grid(nc, nc.min(16), m);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::DhcSiluPad, 2d(l, g),
        [i32: nc, ptr: hc_mid, i32: lowrank, ptr: hc_mid_pad, i32: up_k_pad]
    )
}

/// Fuses 4 dynamic-HC streams via `0.25 * sum_s(sigmoid(gate[s]) * normed[s])`.
pub fn dhc_gated_mix<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    hc_gate: u64,
    hc_normed: u64,
    out_mixed: u64,
    hidden: i32,
    m: i32,
) -> L0Result<()> {
    check_hc_dims("dhc_gated_mix", hidden, m)?;
    let nc = hidden / 32;
    let (l, g) = chunk_grid(nc, 16, m);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::DhcGatedMix, 2d(l, g),
        [i32: nc, i32: hidden, ptr: hc_gate, ptr: hc_normed, ptr: out_mixed]
    )
}

/// Parameters for [`qsa_indexer_score_topk`] matching C++ `QsaIndexerParams`.
#[derive(Debug, Clone, Copy)]
pub struct QsaIndexerLaunchParams {
    /// Number of indexer query heads (must be `4`).
    pub num_q_heads: i32,
    /// Indexer head dimension (must be `128`).
    pub head_dim: i32,
    /// Compressed indexer block size in tokens (typically `4` or `16`).
    pub compress: i32,
    /// Sparse KV selection token budget (e.g. `2048`).
    pub budget: i32,
    /// Active KV token count (overridden by `step_buf->n_kv` when non-zero).
    pub kv_len: i32,
    /// Launch upper bound in compressed blocks (`0` uses `ceil(kv_len / compress)`).
    pub max_blocks: i32,
    /// Attention score scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Apply ReLU before weighted head reduction.
    pub use_relu: bool,
}

impl Default for QsaIndexerLaunchParams {
    fn default() -> Self {
        Self {
            num_q_heads: 4,
            head_dim: 128,
            compress: 4,
            budget: 2048,
            kv_len: 0,
            max_blocks: 0,
            scale: 1.0 / (128.0_f32).sqrt(),
            use_relu: true,
        }
    }
}

/// Real Layer-1 PLE gate + grouped RMSNorm + dilated-3 Conv1D + HC residual add.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat RealPleGateConvAddParams device kernel operands"
)]
pub fn real_ple_gate_conv_add<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    ple_key: u64,
    ple_val: u64,
    x_hc_inout: u64,
    norm_key_w: u64,
    norm_query_w: u64,
    norm_conv_w: u64,
    conv_w: u64,
    conv_hist: u64,
    hidden: i32,
    pos: i32,
    eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        hidden > 0 && (hidden % 32) == 0 && pos >= 0,
        "real_ple_gate_conv_add invalid dims: hidden={hidden}, pos={pos}"
    );
    let sl = |d: i32| if pos >= d { (pos - d) % 10 } else { -1 };
    let params = xedeek_l0::RealPleGateConvAddParams {
        ple_key,
        ple_val,
        x_hc_inout,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        conv_w,
        conv_hist,
        hc_h: 4u64 * (hidden as u64),
        hidden,
        slot_cur: pos % 10,
        slot_m3: sl(3),
        slot_m6: sl(6),
        slot_m9: sl(9),
        inv_h: 1.0 / (hidden as f32),
        eps,
        pad: 0,
    };
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::RealPleGateConvAdd, 2d((16, 1), (1, 4)),
        [pod: &params.to_le_bytes()]
    )
}

/// Normalizes QSA indexer Q/K and updates compressed key cache (`4Q x 128`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat QSA indexer Q/K prep kernel launch operands"
)]
pub fn qsa_indexer_prep_qk<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qk_f16: u64,
    q_norm: Option<u64>,
    k_norm: Option<u64>,
    q_idx_out: Option<u64>,
    k_idx_cache: Option<u64>,
    m: i32,
    pos_start_imm: i32,
    pos_start_dev: Option<u64>,
    compress: i32,
    eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && compress > 0,
        "qsa_indexer_prep_qk invalid dims: m={m}, compress={compress}"
    );
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::QsaIndexerPrepQk, 1d(5, 1),
        [opt: q_idx_out, ptr: qk_f16, i32: m, i32: 5 * 128, opt: q_norm, f32: 1.0 / 128.0, f32: eps,
         opt: k_idx_cache, opt: pos_start_dev, i32: pos_start_imm, i32: compress, opt: k_norm,
         f32: 1.0 / (compress as f32)]
    )
}

/// Batched `m`-row QSA indexer Q/K normalization + compressed K-cache update (`4Q x 128`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat batched QSA indexer Q/K prep kernel launch operands"
)]
pub fn qsa_indexer_prep_qk_batched<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qk_f16: u64,
    q_norm: Option<u64>,
    k_norm: Option<u64>,
    q_idx_out: Option<u64>,
    k_idx_cache: Option<u64>,
    k_idx_causal_out: Option<u64>,
    m: i32,
    pos_start_imm: i32,
    pos_start_dev: Option<u64>,
    compress: i32,
    eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && compress > 0,
        "qsa_indexer_prep_qk_batched invalid dims: m={m}, compress={compress}"
    );
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::QsaIndexerPrepQkBatched, 1d(5, 1),
        [opt: q_idx_out, opt: q_norm, i32: m, ptr: qk_f16, i32: 5 * 128, f32: 1.0 / 128.0, f32: eps,
         opt: k_idx_cache, opt: k_norm, opt: pos_start_dev, i32: pos_start_imm, i32: compress,
         f32: 1.0 / (compress as f32), opt: k_idx_causal_out]
    )
}

fn indexer_blocks(p: QsaIndexerLaunchParams, n_toks: i32) -> L0Result<(i32, i32)> {
    ensure_l0_arg!(
        p.num_q_heads == 4 && p.head_dim == 128 && p.compress > 0 && p.budget > 0,
        "qsa_indexer invalid params"
    );
    let n_bid = (n_toks + p.compress - 1) / p.compress;
    Ok((
        n_bid,
        if p.max_blocks > 0 {
            p.max_blocks
        } else {
            n_bid
        },
    ))
}

/// Scores compressed indexer blocks and runs 4-pass radix Top-K block selection.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat QSA indexer score+topk kernel launch operands"
)]
pub fn qsa_indexer_score_topk<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_idx: u64,
    k_idx: u64,
    head_weights: Option<u64>,
    scores_scratch: u64,
    out_indices: u64,
    out_count: Option<u64>,
    params: QsaIndexerLaunchParams,
    step_buf: Option<u64>,
) -> L0Result<()> {
    let (n_bid, launch_blocks) = indexer_blocks(params, params.kv_len)?;
    ensure_l0_arg!(
        launch_blocks > 0 || step_buf.is_some(),
        "qsa_indexer_score_topk: kv_len <= 0"
    );
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::QsaIndexerScoreTopkStage1, 1d(16, (launch_blocks + 15) / 16),
        [opt: step_buf, i32: n_bid, ptr: k_idx, ptr: q_idx, f32: params.scale,
         bool: params.use_relu, opt: head_weights, ptr: scores_scratch]
    )?;
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::QsaIndexerScoreTopkStage2, 1d(32, 1),
        [opt: step_buf, i32: params.kv_len, i32: n_bid, i32: params.budget, ptr: out_indices,
         opt: out_count, i32: params.compress, ptr: scores_scratch]
    )
}

/// Batched `m`-row causal QSA indexer scoring + 4-pass radix Top-K selection.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat batched QSA indexer score+topk kernel launch operands"
)]
pub fn qsa_indexer_score_topk_batched<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_idx: u64,
    k_idx: u64,
    k_idx_causal: Option<u64>,
    head_weights: Option<u64>,
    scores_scratch: u64,
    out_indices: u64,
    out_count: u64,
    m: i32,
    score_stride: i32,
    out_stride: i32,
    pos_start_imm: i32,
    pos_start_dev: Option<u64>,
    params: QsaIndexerLaunchParams,
) -> L0Result<()> {
    let (_, lb) = indexer_blocks(params, pos_start_imm + m)?;
    ensure_l0_arg!(
        m > 0 && out_stride >= params.budget && lb > 0 && score_stride >= lb,
        "qsa_indexer_score_topk_batched invalid params"
    );
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::QsaIndexerScoreTopkBatchedStage1, 1d(16, (lb + 15) / 16),
        [opt: pos_start_dev, i32: pos_start_imm, i32: m, i32: params.compress, ptr: q_idx,
         opt: k_idx_causal, ptr: k_idx, ptr: scores_scratch, i32: score_stride,
         opt: head_weights, f32: params.scale, bool: params.use_relu]
    )?;
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::QsaIndexerScoreTopkBatchedStage2, 1d(32, m),
        [opt: pos_start_dev, i32: pos_start_imm, i32: params.compress, ptr: scores_scratch,
         i32: score_stride, ptr: out_indices, i32: out_stride, i32: params.budget, ptr: out_count]
    )
}

/// Dispatches Flash-Next GDN input projection (`gdn_qkv` + optional `gdn_z`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next GDN input projection operands"
)]
pub(crate) fn dispatch_gdn_qkv_z<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    gdn: &GdnLayerDeviceWeights,
    x: u64,
    y_qkv: u64,
    gdn_qkv_dim: i32,
    y_z: u64,
    gdn_v_dim: i32,
    has_z: bool,
    m: i32,
    h: i32,
) -> L0Result<()> {
    let lw = |q, w, s, gs, n| LinearWeight {
        quant: q,
        w,
        s,
        global_scale: gs,
        out_features: n,
        in_features: h,
    };
    let qkv = lw(
        gdn.qkv_quant,
        gdn.qkv_w,
        gdn.qkv_s,
        gdn.qkv_gs.0,
        gdn_qkv_dim,
    );
    let z = has_z.then(|| lw(gdn.z_quant, gdn.z_w, gdn.z_s, gdn.z_gs.0, gdn_v_dim));
    crate::linear_dispatch::dispatch_gdn_qkv_z(cat, sink, &qkv, z.as_ref(), x, y_qkv, y_z, m)
}

fn dispatch_qsa_tail<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    qsa: &QsaLayerDeviceWeights,
    x: u64,
    [yg, yi]: [u64; 2],
    [hg, hi]: [bool; 2],
    [m, qd, id, h]: [i32; 4],
) -> L0Result<()> {
    if hg && !qsa.gate_concat {
        dispatch_linear_f16(
            cat,
            sink,
            qsa.gate_quant,
            x,
            qsa.gate_w.addr,
            qsa.gate_s.addr,
            qsa.gate_gs.0,
            yg,
            m,
            qd,
            h,
        )?;
    }
    if hi && !qsa.idx_concat {
        dispatch_linear_f16(
            cat,
            sink,
            qsa.idx_qk_quant,
            x,
            qsa.idx_qk_w.addr,
            qsa.idx_qk_s.addr,
            qsa.idx_qk_gs.0,
            yi,
            m,
            id,
            h,
        )?;
    }
    Ok(())
}

/// Dispatches Flash-Next QSA input projections (`qkv`, optional `attn_gate`, optional `idx_qk`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next QSA input projection operands"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    qsa: &QsaLayerDeviceWeights,
    x: u64,
    y_qkv: u64,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    h: i32,
) -> L0Result<()> {
    let qkv_dim = q_dim + 2 * kv_dim;
    match qsa.qkv_quant {
        WeightQuant::W4A16G128 => {
            let (y1, n1) = if qsa.gate_concat && has_gate {
                (y_gate, q_dim)
            } else {
                (0, 0)
            };
            let (y2, n2) = if qsa.idx_concat && has_idx {
                (y_idx, idx_dim)
            } else {
                (0, 0)
            };
            W4a16Kernels::new(cat).w4a16_linear_split(
                sink,
                &xedeek_l0::W4a16LinearSplitArgs {
                    x,
                    qweight: qsa.qkv_w.addr,
                    scales: qsa.qkv_s.addr,
                    y0: y_qkv,
                    n0: qkv_dim,
                    y1,
                    n1,
                    y2,
                    n2,
                    m,
                    k: h,
                },
                None,
                &[],
            )?;
        }
        WeightQuant::Nvfp4G16 => {
            let gs = qsa.qkv_gs.map(|g| g.0);
            dispatch_qkv_nvfp4(
                cat,
                sink,
                x,
                qsa.qkv_w.addr,
                qsa.qkv_s.addr,
                gs,
                y_qkv,
                m,
                q_dim,
                kv_dim,
                h,
            )?;
        }
        WeightQuant::F16 | WeightQuant::Q8G128 | WeightQuant::W4A16G32Asym => {
            dispatch_linear_f16(
                cat,
                sink,
                qsa.qkv_quant,
                x,
                qsa.qkv_w.addr,
                qsa.qkv_s.addr,
                qsa.qkv_gs[0].0,
                y_qkv,
                m,
                qkv_dim,
                h,
            )?;
        }
    }
    dispatch_qsa_tail(
        cat,
        sink,
        qsa,
        x,
        [y_gate, y_idx],
        [has_gate, has_idx],
        [m, q_dim, idx_dim, h],
    )
}

/// Arena-aware prefill variant of [`dispatch_qsa_qkv_gate_idx`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next QSA prefill input projection operands"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx_arena(
    cat: &KernelCatalog,
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    qsa: &QsaLayerDeviceWeights,
    x: u64,
    d_qkv: DevSlice,
    planar: Option<DevSlice>,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    h: i32,
) -> L0Result<()> {
    if qsa.qkv_quant == WeightQuant::Nvfp4G16 {
        let gs = qsa.qkv_gs.map(|g| g.0);
        dispatch_qkv_nvfp4_arena(
            cat,
            arena,
            list,
            x,
            qsa.qkv_w.addr,
            qsa.qkv_s.addr,
            gs,
            d_qkv,
            planar,
            m,
            q_dim,
            kv_dim,
            h,
        )?;
        return dispatch_qsa_tail(
            cat,
            list,
            qsa,
            x,
            [y_gate, y_idx],
            [has_gate, has_idx],
            [m, q_dim, idx_dim, h],
        );
    }
    dispatch_qsa_qkv_gate_idx(
        cat, list, qsa, x, d_qkv.addr, y_gate, y_idx, has_gate, has_idx, m, q_dim, kv_dim, idx_dim,
        h,
    )
}

#[cfg(test)]
mod tests {
    use crate::causal_target::qkv_scales_equal;
    use crate::flash_next::model_types::{
        GdnLayerDeviceWeights, GlobalScale, LayerDeviceWeights, QsaLayerDeviceWeights,
        SharedExpertWeights,
    };
    use crate::linear_dispatch::WeightQuant;

    #[test]
    fn mixed_layer_quant_defaults_and_selection() {
        let gdn = GdnLayerDeviceWeights::default();
        let qsa = QsaLayerDeviceWeights::default();
        let shared = SharedExpertWeights::default();
        let one = 1.0f32.to_bits();
        assert_eq!(gdn.qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(gdn.qkv_gs.0.to_bits(), one);
        assert_eq!(gdn.z_quant, WeightQuant::W4A16G128);
        assert_eq!(gdn.z_gs.0.to_bits(), one);
        assert_eq!(gdn.out.global_scale.to_bits(), one);
        assert_eq!(qsa.qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(qsa.qkv_gs.map(|g| g.0), [1.0, 1.0, 1.0]);
        assert_eq!(qsa.gate_quant, WeightQuant::W4A16G128);
        assert_eq!(qsa.gate_gs.0.to_bits(), one);
        assert_eq!(qsa.o_proj.global_scale.to_bits(), one);
        assert_eq!(shared.gu_quant, WeightQuant::W4A16G128);
        assert_eq!(shared.dn.global_scale.to_bits(), one);

        let nv_qsa = QsaLayerDeviceWeights {
            qkv_quant: WeightQuant::Nvfp4G16,
            qkv_gs: [0.25, 0.5, 0.75].map(GlobalScale),
            ..QsaLayerDeviceWeights::default()
        };
        let nv_shared = SharedExpertWeights {
            gu_quant: WeightQuant::Nvfp4G16,
            ..SharedExpertWeights::default()
        };
        let mut nv = LayerDeviceWeights::new_qsa(nv_qsa);
        nv.shared_expert = Some(nv_shared);
        assert!(nv.gdn().is_none());
        let nv_q = nv.qsa().expect("QSA variant");
        assert_ne!(nv_q.qkv_quant, qsa.qkv_quant);
        assert!(!qkv_scales_equal(nv_q.qkv_gs.map(|g| g.0)));
        assert_eq!(
            nv.shared_expert.as_ref().map(|s| s.gu_quant),
            Some(WeightQuant::Nvfp4G16)
        );
    }
}
