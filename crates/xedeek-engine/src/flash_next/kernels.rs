//! Flash-Next model-specific kernel dispatch wrappers and shared kernel re-exports.

use xedeek_l0::{
    ensure_l0_arg, launch_args, ComputeSink, HotKernel, KernelCatalog, KernelUnit, L0Result,
    W4a16Kernels,
};

pub use crate::kernels::{
    fused_w4a16_gate_up_silu, gdn_ab_proj_f16, gdn_chunked_prefill, gqa_prefill_256,
    moe_down_grouped_accum, moe_gate_up_swiglu_grouped, moe_router_512_topk,
    moe_router_512_topk_mb_with_batch_meta, moe_router_512_topk_prefill,
    moe_router_512_topk_with_hot_pack, moe_w3a16_down_accum,
    moe_w4a16_down_grouped_accum_hc_inject, moe_w4a16_gate_up_swiglu, SharedGuFusedArgs,
};
pub use crate::lm_head::f16_to_f32;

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
    ensure_l0_arg!(
        hidden > 0 && (hidden % 32) == 0 && m > 0,
        "hc_input_mix invalid dims: hidden={hidden}, m={m}"
    );
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::HcInputMix), KernelUnit::HcQsaPle, || {
            "launch_hc_input_mix_implILi32ELi16EE".to_owned()
        })?;
    let num_chunks = hidden / 32;
    let args = launch_args![
        i32: num_chunks, i32: hidden, ptr: x_hc, ptr: h_pre, ptr: x_in,
        bool: h_res.is_some() && x_hc_out.is_some(), opt: h_res, opt: x_hc_out,
    ];
    sink.exec_2d(
        kernel,
        (16, 1),
        (((num_chunks + 15) / 16) as u32, m as u32),
        &args,
    )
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
    ensure_l0_arg!(
        hidden > 0 && (hidden % 32) == 0 && m > 0,
        "hc_block_inject invalid dims: hidden={hidden}, m={m}"
    );
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::HcBlockInject), KernelUnit::HcQsaPle, || {
            "launch_hc_block_inject_implILi32ELi16EE".to_owned()
        })?;
    let num_chunks = hidden / 32;
    let args = launch_args![
        i32: num_chunks, i32: hidden, ptr: block_out, ptr: h_post, ptr: x_hc, ptr: x_hc_out,
        bool: h_res.is_some(), opt: h_res,
    ];
    sink.exec_2d(
        kernel,
        (16, 1),
        (((num_chunks + 15) / 16) as u32, m as u32),
        &args,
    )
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
    ensure_l0_arg!(
        hidden > 0 && (hidden % 32) == 0 && m > 0 && (out_b.is_some() == h_post_b.is_some()),
        "hc_dual_block_inject_with_residual invalid dims: hidden={hidden}, m={m}"
    );
    let (has_res, has_b, chunk64) = (y_cpu.is_some(), out_b.is_some(), (hidden % 64) == 0);
    let (chunk, local) = if chunk64 { (64, 8) } else { (32, 16) };
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::HcDualBlockInject {
            chunk64,
            has_res,
            has_b,
        }),
        KernelUnit::HcQsaPle,
        || {
            format!(
                "launch_hc_dual_block_inject_implILi{chunk}ELi{local}ELb{}ELb{}EE",
                usize::from(has_res),
                usize::from(has_b)
            )
        },
    )?;
    let num_chunks = hidden / chunk;
    let args = launch_args![
        i32: num_chunks, i32: hidden, ptr: out_a,
        if has_res => { opt: y_cpu },
        ptr: h_post_a, ptr: x_hc, ptr: x_hc_out,
        if has_b => { opt: out_b, opt: h_post_b },
    ];
    sink.exec_2d(
        kernel,
        (local as u32, 1),
        (((num_chunks + local - 1) / local) as u32, m as u32),
        &args,
    )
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
    ensure_l0_arg!(
        hidden > 0 && (hidden % 32) == 0 && m > 0,
        "dhc_4stream_rmsnorm_inject_post invalid dims: hidden={hidden}, m={m}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dhc4StreamRmsnormInjectPost),
        KernelUnit::HcQsaPle,
        || "launch_dhc_4stream_rmsnorm_inject_postERN".to_owned(),
    )?;
    let args = launch_args![
        i32: hidden, ptr: x_hc, ptr: hc_norm_w, ptr: out_normed, f32: 1.0 / (hidden as f32),
        f32: eps, i32: 4 * hidden, bool: inject_w_f16.is_some() && out_post.is_some(),
        opt: inject_w_f16, opt: out_post,
    ];
    sink.exec_2d(kernel, (32, 1), (1, m as u32), &args)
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
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::DhcSiluPad), KernelUnit::HcQsaPle, || {
            "launch_dhc_silu_padERN".to_owned()
        })?;
    let n_chunks = up_k_pad / 16;
    let local = n_chunks.min(16);
    let args =
        launch_args![i32: n_chunks, ptr: hc_mid, i32: lowrank, ptr: hc_mid_pad, i32: up_k_pad];
    sink.exec_2d(
        kernel,
        (local as u32, 1),
        (((n_chunks + local - 1) / local) as u32, m as u32),
        &args,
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
    ensure_l0_arg!(
        hidden > 0 && (hidden % 32) == 0 && m > 0,
        "dhc_gated_mix invalid dims: hidden={hidden}, m={m}"
    );
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::DhcGatedMix), KernelUnit::HcQsaPle, || {
            "launch_dhc_gated_mixERN".to_owned()
        })?;
    let n_chunks = hidden / 32;
    let args =
        launch_args![i32: n_chunks, i32: hidden, ptr: hc_gate, ptr: hc_normed, ptr: out_mixed];
    sink.exec_2d(
        kernel,
        (16, 1),
        (((n_chunks + 15) / 16) as u32, m as u32),
        &args,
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
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::RealPleGateConvAdd),
        KernelUnit::HcQsaPle,
        || "launch_real_ple_gate_conv_addERN".to_owned(),
    )?;
    let slot = |d: i32| if pos >= d { (pos - d) % 10 } else { -1 };
    let args = launch_args![
        i32: hidden, ptr: ple_key, ptr: x_hc_inout, ptr: norm_key_w, ptr: norm_query_w,
        ptr: norm_conv_w, f32: 1.0 / (hidden as f32), f32: eps, ptr: ple_val, ptr: conv_hist,
        i32: pos % 10, u64: 4u64 * (hidden as u64), i32: slot(3), i32: slot(6), i32: slot(9),
        ptr: conv_w,
    ];
    sink.exec_2d(kernel, (16, 1), (1, 4), &args)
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
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::QsaIndexerPrepQk),
        KernelUnit::HcQsaPle,
        || "launch_qsa_indexer_prep_qkERN".to_owned(),
    )?;
    let args = launch_args![
        opt: q_idx_out, ptr: qk_f16, i32: m, i32: 5 * 128, opt: q_norm, f32: 1.0 / 128.0,
        f32: eps, opt: k_idx_cache, opt: pos_start_dev, i32: pos_start_imm, i32: compress,
        opt: k_norm, f32: 1.0 / (compress as f32),
    ];
    sink.exec_1d(kernel, 5, 1, &args)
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
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::QsaIndexerPrepQkBatched),
        KernelUnit::HcQsaPle,
        || "launch_qsa_indexer_prep_qk_batchedERN".to_owned(),
    )?;
    let args = launch_args![
        opt: q_idx_out, opt: q_norm, i32: m, ptr: qk_f16, i32: 5 * 128, f32: 1.0 / 128.0,
        f32: eps, opt: k_idx_cache, opt: k_norm, opt: pos_start_dev, i32: pos_start_imm,
        i32: compress, f32: 1.0 / (compress as f32), opt: k_idx_causal_out,
    ];
    sink.exec_1d(kernel, 5, 1, &args)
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
    ensure_l0_arg!(
        params.num_q_heads == 4
            && params.head_dim == 128
            && params.compress > 0
            && params.budget > 0,
        "qsa_indexer_score_topk invalid params"
    );
    let n_bid_imm = (params.kv_len + params.compress - 1) / params.compress;
    let launch_blocks = if params.max_blocks > 0 {
        params.max_blocks
    } else {
        n_bid_imm
    };
    ensure_l0_arg!(
        launch_blocks > 0 || step_buf.is_some(),
        "qsa_indexer_score_topk: kv_len <= 0"
    );
    let score_k = catalog.hot_or_find(
        Some(HotKernel::QsaIndexerScoreTopkStage1),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.execution_env().slm_size == 0
                && k.name().contains("launch_qsa_indexer_score_topkER")
        },
    )?;
    let radix_k = catalog.hot_or_find(
        Some(HotKernel::QsaIndexerScoreTopkStage2),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.execution_env().slm_size > 0
                && k.name().contains("launch_qsa_indexer_score_topkER")
        },
    )?;
    let args1 = launch_args![
        opt: step_buf, i32: n_bid_imm, ptr: k_idx, ptr: q_idx, f32: params.scale,
        bool: params.use_relu, opt: head_weights, ptr: scores_scratch,
    ];
    sink.exec_1d(score_k, 16, ((launch_blocks + 15) / 16) as u32, &args1)?;
    let args2 = launch_args![
        opt: step_buf, i32: params.kv_len, i32: n_bid_imm, i32: params.budget,
        ptr: out_indices, opt: out_count, i32: params.compress, ptr: scores_scratch,
    ];
    sink.exec_1d(radix_k, 32, 1, &args2)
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
    ensure_l0_arg!(
        m > 0
            && params.num_q_heads == 4
            && params.head_dim == 128
            && params.compress > 0
            && params.budget > 0
            && out_stride >= params.budget,
        "qsa_indexer_score_topk_batched invalid params"
    );
    let max_bid_imm = (pos_start_imm + m + params.compress - 1) / params.compress;
    let launch_blocks = if params.max_blocks > 0 {
        params.max_blocks
    } else {
        max_bid_imm
    };
    ensure_l0_arg!(
        launch_blocks > 0 && score_stride >= launch_blocks,
        "qsa_indexer_score_topk_batched invalid launch_blocks={launch_blocks}/score_stride={score_stride}"
    );
    let score_k = catalog.hot_or_find(
        Some(HotKernel::QsaIndexerScoreTopkBatchedStage1),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.execution_env().slm_size == 0
                && k.name().contains("launch_qsa_indexer_score_topk_batchedER")
        },
    )?;
    let radix_k = catalog.hot_or_find(
        Some(HotKernel::QsaIndexerScoreTopkBatchedStage2),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.execution_env().slm_size > 0
                && k.name().contains("launch_qsa_indexer_score_topk_batchedER")
        },
    )?;
    let args1 = launch_args![
        opt: pos_start_dev, i32: pos_start_imm, i32: params.compress, ptr: q_idx,
        opt: k_idx_causal, ptr: k_idx, ptr: scores_scratch, i32: score_stride,
        opt: head_weights, f32: params.scale, bool: params.use_relu,
    ];
    sink.exec_2d(
        score_k,
        (16, 1),
        (((launch_blocks + 15) / 16) as u32, m as u32),
        &args1,
    )?;
    let args2 = launch_args![
        opt: pos_start_dev, i32: pos_start_imm, i32: params.compress, ptr: scores_scratch,
        i32: score_stride, ptr: out_indices, i32: out_stride, i32: params.budget, ptr: out_count,
    ];
    sink.exec_1d(radix_k, 32, m as u32, &args2)
}

/// Dispatches Flash-Next GDN input projection (`gdn_qkv` + optional `gdn_z`), preserving the
/// fused W4A16 split fast path whenever both projections are `W4A16G128`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next GDN input projection operands"
)]
pub(crate) fn dispatch_gdn_qkv_z<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    dl: &crate::flash_next::model_types::LayerDeviceWeights,
    x: u64,
    y_qkv: u64,
    gdn_qkv_dim: i32,
    y_z: u64,
    gdn_v_dim: i32,
    has_z: bool,
    m: i32,
    hidden: i32,
) -> L0Result<()> {
    use crate::lm_head::{dispatch_linear_f16, WeightQuant};

    if dl.gdn_qkv_quant == WeightQuant::W4A16G128
        && (!has_z || dl.gdn_z_quant == WeightQuant::W4A16G128)
    {
        return W4a16Kernels::new(catalog).w4a16_linear_split(
            sink,
            x,
            dl.gdn_qkv_w.addr,
            dl.gdn_qkv_s.addr,
            y_qkv,
            gdn_qkv_dim,
            if has_z { y_z } else { 0 },
            if has_z { gdn_v_dim } else { 0 },
            0,
            0,
            m,
            hidden,
            None,
            &[],
        );
    }
    dispatch_linear_f16(
        catalog,
        sink,
        dl.gdn_qkv_quant,
        x,
        dl.gdn_qkv_w.addr,
        dl.gdn_qkv_s.addr,
        dl.gdn_qkv_gs,
        y_qkv,
        m,
        gdn_qkv_dim,
        hidden,
    )?;
    if has_z {
        dispatch_linear_f16(
            catalog,
            sink,
            dl.gdn_z_quant,
            x,
            dl.gdn_z_w.addr,
            dl.gdn_z_s.addr,
            dl.gdn_z_gs,
            y_z,
            m,
            gdn_v_dim,
            hidden,
        )?;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared QSA gate/idx tail dispatch"
)]
fn dispatch_qsa_gate_idx_tail<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    dl: &crate::flash_next::model_types::LayerDeviceWeights,
    x: u64,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    idx_qk_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    use crate::lm_head::dispatch_linear_f16;
    if has_gate && !dl.qsa_gate_concat {
        dispatch_linear_f16(
            catalog,
            sink,
            dl.gate_quant,
            x,
            dl.gate_w.addr,
            dl.gate_s.addr,
            dl.gate_gs,
            y_gate,
            m,
            q_dim,
            hidden,
        )?;
    }
    if has_idx && !dl.qsa_idx_concat {
        dispatch_linear_f16(
            catalog,
            sink,
            dl.idx_qk_quant,
            x,
            dl.idx_qk_w.addr,
            dl.idx_qk_s.addr,
            dl.idx_qk_gs,
            y_idx,
            m,
            idx_qk_dim,
            hidden,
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
    catalog: &KernelCatalog,
    sink: &mut S,
    dl: &crate::flash_next::model_types::LayerDeviceWeights,
    x: u64,
    y_qkv: u64,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_qk_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    use crate::lm_head::{dispatch_linear_f16, dispatch_qkv_nvfp4, WeightQuant};

    let qkv_dim = q_dim + 2 * kv_dim;
    match dl.qkv_quant {
        WeightQuant::W4A16G128 => {
            let (n1, p1) = if dl.qsa_gate_concat && has_gate {
                (q_dim, y_gate)
            } else {
                (0, 0)
            };
            let (n2, p2) = if dl.qsa_idx_concat && has_idx {
                (idx_qk_dim, y_idx)
            } else {
                (0, 0)
            };
            W4a16Kernels::new(catalog).w4a16_linear_split(
                sink,
                x,
                dl.qkv_w.addr,
                dl.qkv_s.addr,
                y_qkv,
                qkv_dim,
                p1,
                n1,
                p2,
                n2,
                m,
                hidden,
                None,
                &[],
            )?;
        }
        WeightQuant::Nvfp4G16 => {
            dispatch_qkv_nvfp4(
                catalog,
                sink,
                x,
                dl.qkv_w.addr,
                dl.qkv_s.addr,
                dl.qkv_gs,
                y_qkv,
                m,
                q_dim,
                kv_dim,
                hidden,
            )?;
        }
        WeightQuant::Q8G128 => {
            dispatch_linear_f16(
                catalog,
                sink,
                WeightQuant::Q8G128,
                x,
                dl.qkv_w.addr,
                dl.qkv_s.addr,
                dl.qkv_gs[0],
                y_qkv,
                m,
                qkv_dim,
                hidden,
            )?;
        }
    }
    dispatch_qsa_gate_idx_tail(
        catalog, sink, dl, x, y_gate, y_idx, has_gate, has_idx, m, q_dim, idx_qk_dim, hidden,
    )
}

/// Arena-aware prefill variant of [`dispatch_qsa_qkv_gate_idx`] that uses planar XMX DPAS GEMMs
/// for `NVFP4_G16` QKV when `m > 8` and Q/K/V global scales differ.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next QSA prefill input projection operands"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx_arena(
    catalog: &KernelCatalog,
    arena: &mut xedeek_l0::DeviceArena,
    list: &mut xedeek_l0::ImmediateList,
    dl: &crate::flash_next::model_types::LayerDeviceWeights,
    x: u64,
    d_qkv: crate::causal_target::DevSlice,
    planar_scratch: Option<crate::causal_target::DevSlice>,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_qk_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    use crate::lm_head::{dispatch_qkv_nvfp4_arena, WeightQuant};

    if dl.qkv_quant == WeightQuant::Nvfp4G16 {
        dispatch_qkv_nvfp4_arena(
            catalog,
            arena,
            list,
            x,
            dl.qkv_w.addr,
            dl.qkv_s.addr,
            dl.qkv_gs,
            d_qkv,
            planar_scratch,
            m,
            q_dim,
            kv_dim,
            hidden,
        )?;
        return dispatch_qsa_gate_idx_tail(
            catalog, list, dl, x, y_gate, y_idx, has_gate, has_idx, m, q_dim, idx_qk_dim, hidden,
        );
    }
    dispatch_qsa_qkv_gate_idx(
        catalog, list, dl, x, d_qkv.addr, y_gate, y_idx, has_gate, has_idx, m, q_dim, kv_dim,
        idx_qk_dim, hidden,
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
        assert_eq!(dl.gdn_qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.gdn_qkv_gs.to_bits(), 1.0f32.to_bits());
        assert_eq!(dl.gdn_z_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.gdn_z_gs.to_bits(), 1.0f32.to_bits());
        assert_eq!(dl.qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.qkv_gs, [1.0, 1.0, 1.0]);
        assert_eq!(dl.gate_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.gate_gs.to_bits(), 1.0f32.to_bits());
        assert_eq!(dl.shared_gu_quant, WeightQuant::W4A16G128);
        assert_eq!(dl.o_proj.global_scale.to_bits(), 1.0f32.to_bits());
        assert_eq!(dl.shared_dn.global_scale.to_bits(), 1.0f32.to_bits());

        let layer_nv = LayerDeviceWeights {
            qkv_quant: WeightQuant::Nvfp4G16,
            qkv_gs: [0.25, 0.5, 0.75],
            shared_gu_quant: WeightQuant::Nvfp4G16,
            ..LayerDeviceWeights::default()
        };
        assert_ne!(layer_nv.qkv_quant, dl.qkv_quant);
        assert!(!qkv_scales_equal(layer_nv.qkv_gs));
        assert_eq!(layer_nv.shared_gu_quant, WeightQuant::Nvfp4G16);
    }
}
