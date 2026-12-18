//! Flash-Next model-specific kernel dispatch wrappers and shared kernel re-exports.

use xedeek_l0::{
    ensure_l0_arg, launch_args, ComputeSink, DeviceArena, HotKernel, ImmediateList, Kernel,
    KernelCatalog, KernelUnit, L0Result, LaunchArgs, W4a16Kernels,
};

use crate::causal_target::DevSlice;
use crate::flash_next::model_types::LayerDeviceWeights;
pub use crate::kernels::{
    fused_w4a16_gate_up_silu, gdn_ab_proj_f16, gdn_chunked_prefill, gqa_prefill_256,
    moe_down_grouped_accum, moe_gate_up_swiglu_grouped, moe_router_512_topk,
    moe_router_512_topk_mb_with_batch_meta, moe_router_512_topk_prefill,
    moe_router_512_topk_with_hot_pack, moe_w3a16_down_accum,
    moe_w4a16_down_grouped_accum_hc_inject, moe_w4a16_gate_up_swiglu, SharedGuFusedArgs,
};
use crate::lm_head::{
    dispatch_linear_f16, dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena, WeightQuant,
};
pub use crate::lm_head::{f16_to_f32, q8_lm_head};

#[inline]
fn hc_esimd<'a>(cat: &'a KernelCatalog, hot: HotKernel, sym: &str) -> L0Result<&'a Kernel> {
    cat.hot_or_find_esimd(Some(hot), KernelUnit::HcQsaPle, || sym.to_owned())
}

#[inline]
fn check_hc_dims(name: &str, h: i32, m: i32) -> L0Result<()> {
    ensure_l0_arg!(
        h > 0 && (h % 32) == 0 && m > 0,
        "{name} invalid dims: hidden={h}, m={m}"
    );
    Ok(())
}

#[inline]
fn exec_2d_chunks<S: ComputeSink + ?Sized>(
    sink: &mut S,
    k: &Kernel,
    chunks: i32,
    local: i32,
    m: i32,
    args: &LaunchArgs,
) -> L0Result<()> {
    let gx = ((chunks + local - 1) / local) as u32;
    sink.exec_2d(k, (local as u32, 1), (gx, m as u32), args)
}

fn find_indexer_pair<'a>(
    cat: &'a KernelCatalog,
    h1: HotKernel,
    h2: HotKernel,
    sym: &str,
) -> L0Result<(&'a Kernel, &'a Kernel)> {
    let find = |hot, slm_nz: bool| {
        cat.hot_or_find(Some(hot), KernelUnit::HcQsaPle, |k| {
            let e = k.execution_env();
            e.simd_size == 1 && (e.slm_size > 0) == slm_nz && k.name().contains(sym)
        })
    };
    Ok((find(h1, false)?, find(h2, true)?))
}

#[inline]
fn lin<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    q: WeightQuant,
    w: (DevSlice, DevSlice, f32),
    xy: [u64; 2],
    dims: [i32; 3],
) -> L0Result<()> {
    dispatch_linear_f16(
        cat, sink, q, xy[0], w.0.addr, w.1.addr, w.2, xy[1], dims[0], dims[1], dims[2],
    )
}

#[inline]
fn w4_split<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    x: u64,
    ws: (DevSlice, DevSlice),
    [(y0, n0), (y1, n1), (y2, n2)]: [(u64, i32); 3],
    [m, k]: [i32; 2],
) -> L0Result<()> {
    W4a16Kernels::new(cat).w4a16_linear_split(
        sink,
        x,
        ws.0.addr,
        ws.1.addr,
        y0,
        n0,
        y1,
        n1,
        y2,
        n2,
        m,
        k,
        None,
        &[],
    )
}

/// Dispatches 4-stream Hyper-Connections input aggregation (`hc_count == 4`).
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
    let k = hc_esimd(
        catalog,
        HotKernel::HcInputMix,
        "launch_hc_input_mix_implILi32ELi16EE",
    )?;
    let nc = hidden / 32;
    let hr = h_res.is_some() && x_hc_out.is_some();
    let args = launch_args![i32: nc, i32: hidden, ptr: x_hc, ptr: h_pre, ptr: x_in, bool: hr, opt: h_res, opt: x_hc_out];
    exec_2d_chunks(sink, k, nc, 16, m, &args)
}

/// Dispatches 4-stream Hyper-Connections block residual injection (`hc_count == 4`).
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
    let k = hc_esimd(
        catalog,
        HotKernel::HcBlockInject,
        "launch_hc_block_inject_implILi32ELi16EE",
    )?;
    let nc = hidden / 32;
    let args = launch_args![i32: nc, i32: hidden, ptr: block_out, ptr: h_post, ptr: x_hc, ptr: x_hc_out, bool: h_res.is_some(), opt: h_res];
    exec_2d_chunks(sink, k, nc, 16, m, &args)
}

/// Fused single-pass dual block + optional residual HC-4 injection.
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
    let hot = HotKernel::HcDualBlockInject {
        chunk64,
        has_res,
        has_b,
    };
    let k = catalog.hot_or_find_esimd(Some(hot), KernelUnit::HcQsaPle, || {
        let (r, b) = (usize::from(has_res), usize::from(has_b));
        format!("launch_hc_dual_block_inject_implILi{chunk}ELi{local}ELb{r}ELb{b}EE")
    })?;
    let nc = hidden / chunk;
    let args = launch_args![
        i32: nc, i32: hidden, ptr: out_a,
        if has_res => { opt: y_cpu },
        ptr: h_post_a, ptr: x_hc, ptr: x_hc_out,
        if has_b => { opt: out_b, opt: h_post_b },
    ];
    exec_2d_chunks(sink, k, nc, local, m, &args)
}

/// Fused Dynamic HC-4 4-stream RMSNorm + optional FP16 `inject_w` post-scale.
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
    let sym = "launch_dhc_4stream_rmsnorm_inject_postERN";
    let k = hc_esimd(catalog, HotKernel::Dhc4StreamRmsnormInjectPost, sym)?;
    let hp = inject_w_f16.is_some() && out_post.is_some();
    let args = launch_args![
        i32: hidden, ptr: x_hc, ptr: hc_norm_w, ptr: out_normed, f32: 1.0 / (hidden as f32),
        f32: eps, i32: 4 * hidden, bool: hp, opt: inject_w_f16, opt: out_post,
    ];
    sink.exec_2d(k, (32, 1), (1, m as u32), &args)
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
    let ok = lowrank >= 0 && up_k_pad > 0 && lowrank <= up_k_pad && (up_k_pad % 16) == 0 && m > 0;
    ensure_l0_arg!(
        ok,
        "dhc_silu_pad invalid dims: lowrank={lowrank}, up_k_pad={up_k_pad}, m={m}"
    );
    let k = hc_esimd(catalog, HotKernel::DhcSiluPad, "launch_dhc_silu_padERN")?;
    let nc = up_k_pad / 16;
    let args = launch_args![i32: nc, ptr: hc_mid, i32: lowrank, ptr: hc_mid_pad, i32: up_k_pad];
    exec_2d_chunks(sink, k, nc, nc.min(16), m, &args)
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
    let k = hc_esimd(catalog, HotKernel::DhcGatedMix, "launch_dhc_gated_mixERN")?;
    let nc = hidden / 32;
    let args = launch_args![i32: nc, i32: hidden, ptr: hc_gate, ptr: hc_normed, ptr: out_mixed];
    exec_2d_chunks(sink, k, nc, 16, m, &args)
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
    let ok = hidden > 0 && (hidden % 32) == 0 && pos >= 0;
    ensure_l0_arg!(
        ok,
        "real_ple_gate_conv_add invalid dims: hidden={hidden}, pos={pos}"
    );
    let k = hc_esimd(
        catalog,
        HotKernel::RealPleGateConvAdd,
        "launch_real_ple_gate_conv_addERN",
    )?;
    let sl = |d: i32| if pos >= d { (pos - d) % 10 } else { -1 };
    let args = launch_args![
        i32: hidden, ptr: ple_key, ptr: x_hc_inout, ptr: norm_key_w, ptr: norm_query_w,
        ptr: norm_conv_w, f32: 1.0 / (hidden as f32), f32: eps, ptr: ple_val, ptr: conv_hist,
        i32: pos % 10, u64: 4u64 * (hidden as u64), i32: sl(3), i32: sl(6), i32: sl(9), ptr: conv_w,
    ];
    sink.exec_2d(k, (16, 1), (1, 4), &args)
}

/// Normalizes QSA indexer Q/K and updates compressed key cache (`4Q x 128`).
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
    let k = hc_esimd(
        catalog,
        HotKernel::QsaIndexerPrepQk,
        "launch_qsa_indexer_prep_qkERN",
    )?;
    let args = launch_args![
        opt: q_idx_out, ptr: qk_f16, i32: m, i32: 5 * 128, opt: q_norm, f32: 1.0 / 128.0, f32: eps,
        opt: k_idx_cache, opt: pos_start_dev, i32: pos_start_imm, i32: compress, opt: k_norm, f32: 1.0 / (compress as f32),
    ];
    sink.exec_1d(k, 5, 1, &args)
}

/// Batched `m`-row QSA indexer Q/K normalization + compressed K-cache update (`4Q x 128`).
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
    let k = hc_esimd(
        catalog,
        HotKernel::QsaIndexerPrepQkBatched,
        "launch_qsa_indexer_prep_qk_batchedERN",
    )?;
    let args = launch_args![
        opt: q_idx_out, opt: q_norm, i32: m, ptr: qk_f16, i32: 5 * 128, f32: 1.0 / 128.0, f32: eps,
        opt: k_idx_cache, opt: k_norm, opt: pos_start_dev, i32: pos_start_imm, i32: compress,
        f32: 1.0 / (compress as f32), opt: k_idx_causal_out,
    ];
    sink.exec_1d(k, 5, 1, &args)
}

fn indexer_blocks(p: QsaIndexerLaunchParams, n_toks: i32) -> L0Result<(i32, i32)> {
    let ok = p.num_q_heads == 4 && p.head_dim == 128 && p.compress > 0 && p.budget > 0;
    ensure_l0_arg!(ok, "qsa_indexer invalid params");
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
    let (h1, h2) = (
        HotKernel::QsaIndexerScoreTopkStage1,
        HotKernel::QsaIndexerScoreTopkStage2,
    );
    let (s_k, r_k) = find_indexer_pair(catalog, h1, h2, "launch_qsa_indexer_score_topkER")?;
    let a1 = launch_args![opt: step_buf, i32: n_bid, ptr: k_idx, ptr: q_idx, f32: params.scale, bool: params.use_relu, opt: head_weights, ptr: scores_scratch];
    sink.exec_1d(s_k, 16, ((launch_blocks + 15) / 16) as u32, &a1)?;
    let a2 = launch_args![opt: step_buf, i32: params.kv_len, i32: n_bid, i32: params.budget, ptr: out_indices, opt: out_count, i32: params.compress, ptr: scores_scratch];
    sink.exec_1d(r_k, 32, 1, &a2)
}

/// Batched `m`-row causal QSA indexer scoring + 4-pass radix Top-K selection.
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
    let ok = m > 0 && out_stride >= params.budget && lb > 0 && score_stride >= lb;
    ensure_l0_arg!(ok, "qsa_indexer_score_topk_batched invalid params");
    let h1 = HotKernel::QsaIndexerScoreTopkBatchedStage1;
    let h2 = HotKernel::QsaIndexerScoreTopkBatchedStage2;
    let (s_k, r_k) = find_indexer_pair(catalog, h1, h2, "launch_qsa_indexer_score_topk_batchedER")?;
    let a1 = launch_args![
        opt: pos_start_dev, i32: pos_start_imm, i32: params.compress, ptr: q_idx, opt: k_idx_causal,
        ptr: k_idx, ptr: scores_scratch, i32: score_stride, opt: head_weights, f32: params.scale, bool: params.use_relu,
    ];
    exec_2d_chunks(sink, s_k, lb, 16, m, &a1)?;
    let a2 = launch_args![
        opt: pos_start_dev, i32: pos_start_imm, i32: params.compress, ptr: scores_scratch,
        i32: score_stride, ptr: out_indices, i32: out_stride, i32: params.budget, ptr: out_count,
    ];
    sink.exec_1d(r_k, 32, m as u32, &a2)
}

/// Dispatches Flash-Next GDN input projection (`gdn_qkv` + optional `gdn_z`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next GDN input projection operands"
)]
pub(crate) fn dispatch_gdn_qkv_z<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    x: u64,
    y_qkv: u64,
    gdn_qkv_dim: i32,
    y_z: u64,
    gdn_v_dim: i32,
    has_z: bool,
    m: i32,
    h: i32,
) -> L0Result<()> {
    let w4 = WeightQuant::W4A16G128;
    if dl.gdn_qkv_quant == w4 && (!has_z || dl.gdn_z_quant == w4) {
        let z = if has_z { (y_z, gdn_v_dim) } else { (0, 0) };
        let outs = [(y_qkv, gdn_qkv_dim), z, (0, 0)];
        return w4_split(cat, sink, x, (dl.gdn_qkv_w, dl.gdn_qkv_s), outs, [m, h]);
    }
    let wq = (dl.gdn_qkv_w, dl.gdn_qkv_s, dl.gdn_qkv_gs);
    lin(
        cat,
        sink,
        dl.gdn_qkv_quant,
        wq,
        [x, y_qkv],
        [m, gdn_qkv_dim, h],
    )?;
    if has_z {
        let wz = (dl.gdn_z_w, dl.gdn_z_s, dl.gdn_z_gs);
        lin(cat, sink, dl.gdn_z_quant, wz, [x, y_z], [m, gdn_v_dim, h])?;
    }
    Ok(())
}

fn dispatch_qsa_tail<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    x: u64,
    [yg, yi]: [u64; 2],
    [hg, hi]: [bool; 2],
    [m, qd, id, h]: [i32; 4],
) -> L0Result<()> {
    if hg && !dl.qsa_gate_concat {
        lin(
            cat,
            sink,
            dl.gate_quant,
            (dl.gate_w, dl.gate_s, dl.gate_gs),
            [x, yg],
            [m, qd, h],
        )?;
    }
    if hi && !dl.qsa_idx_concat {
        lin(
            cat,
            sink,
            dl.idx_qk_quant,
            (dl.idx_qk_w, dl.idx_qk_s, dl.idx_qk_gs),
            [x, yi],
            [m, id, h],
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
    dl: &LayerDeviceWeights,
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
    match dl.qkv_quant {
        WeightQuant::W4A16G128 => {
            let g = if dl.qsa_gate_concat && has_gate {
                (y_gate, q_dim)
            } else {
                (0, 0)
            };
            let i = if dl.qsa_idx_concat && has_idx {
                (y_idx, idx_dim)
            } else {
                (0, 0)
            };
            w4_split(
                cat,
                sink,
                x,
                (dl.qkv_w, dl.qkv_s),
                [(y_qkv, qkv_dim), g, i],
                [m, h],
            )?;
        }
        WeightQuant::Nvfp4G16 => {
            let (w, s, gs) = (dl.qkv_w.addr, dl.qkv_s.addr, dl.qkv_gs);
            dispatch_qkv_nvfp4(cat, sink, x, w, s, gs, y_qkv, m, q_dim, kv_dim, h)?;
        }
        WeightQuant::Q8G128 => {
            let w = (dl.qkv_w, dl.qkv_s, dl.qkv_gs[0]);
            lin(
                cat,
                sink,
                WeightQuant::Q8G128,
                w,
                [x, y_qkv],
                [m, qkv_dim, h],
            )?;
        }
    }
    let (ys, fl, dm) = ([y_gate, y_idx], [has_gate, has_idx], [m, q_dim, idx_dim, h]);
    dispatch_qsa_tail(cat, sink, dl, x, ys, fl, dm)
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
    dl: &LayerDeviceWeights,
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
    if dl.qkv_quant == WeightQuant::Nvfp4G16 {
        let (w, s, gs) = (dl.qkv_w.addr, dl.qkv_s.addr, dl.qkv_gs);
        dispatch_qkv_nvfp4_arena(
            cat, arena, list, x, w, s, gs, d_qkv, planar, m, q_dim, kv_dim, h,
        )?;
        let (ys, fl, dm) = ([y_gate, y_idx], [has_gate, has_idx], [m, q_dim, idx_dim, h]);
        return dispatch_qsa_tail(cat, list, dl, x, ys, fl, dm);
    }
    let y = d_qkv.addr;
    dispatch_qsa_qkv_gate_idx(
        cat, list, dl, x, y, y_gate, y_idx, has_gate, has_idx, m, q_dim, kv_dim, idx_dim, h,
    )
}

#[cfg(test)]
mod tests {
    use crate::causal_target::qkv_scales_equal;
    use crate::flash_next::model_types::LayerDeviceWeights;
    use crate::lm_head::WeightQuant;

    #[test]
    fn mixed_layer_quant_defaults_and_selection() {
        let dl = LayerDeviceWeights::default();
        let one = 1.0f32.to_bits();
        assert_eq!(dl.gdn_qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.gdn_qkv_gs.to_bits(), one);
        assert_eq!(dl.gdn_z_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.gdn_z_gs.to_bits(), one);
        assert_eq!(dl.qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.qkv_gs, [1.0, 1.0, 1.0]);
        assert_eq!(dl.gate_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.gate_gs.to_bits(), one);
        assert_eq!(dl.shared_gu_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.o_proj.global_scale.to_bits(), one);
        assert_eq!(dl.shared_dn.global_scale.to_bits(), one);

        let nv = LayerDeviceWeights {
            qkv_quant: WeightQuant::Nvfp4G16,
            qkv_gs: [0.25, 0.5, 0.75],
            shared_gu_quant: WeightQuant::Nvfp4G16,
            ..LayerDeviceWeights::default()
        };
        assert_ne!(nv.qkv_quant, dl.qkv_quant);
        assert!(!qkv_scales_equal(nv.qkv_gs));
        assert_eq!(nv.shared_gu_quant, WeightQuant::Nvfp4G16);
    }
}
