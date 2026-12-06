//! Flash-Next model-specific kernel dispatch wrappers and shared kernel re-exports.

use xedeek_l0::{
    AttnGateType, ComputeSink, GroupCount, GroupSize, HotKernel, KernelCatalog, KernelUnit,
    L0Error, L0Result, LaunchArgs, PlanarSplit3,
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
    if hidden <= 0 || (hidden % 32) != 0 || m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "hc_input_mix invalid dims: hidden={hidden}, m={m}"
        )));
    }
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::HcInputMix), KernelUnit::HcQsaPle, || {
            "launch_hc_input_mix_implILi32ELi16EE".to_owned()
        })?;
    let num_chunks = hidden / 32;
    let num_wgs_x = ((num_chunks + 15) / 16) as u32;
    let do_res = h_res.is_some() && x_hc_out.is_some();

    let args = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .scalar_i32(hidden)
        .device_addr(x_hc)
        .device_addr(h_pre)
        .device_addr(x_in)
        .scalar_bool(do_res)
        .device_addr(h_res.unwrap_or(0))
        .device_addr(x_hc_out.unwrap_or(0));

    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(num_wgs_x, m as u32, 1),
        &args,
        None,
        &[],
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
    if hidden <= 0 || (hidden % 32) != 0 || m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "hc_block_inject invalid dims: hidden={hidden}, m={m}"
        )));
    }
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::HcBlockInject), KernelUnit::HcQsaPle, || {
            "launch_hc_block_inject_implILi32ELi16EE".to_owned()
        })?;
    let num_chunks = hidden / 32;
    let num_wgs_x = ((num_chunks + 15) / 16) as u32;

    let args = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .scalar_i32(hidden)
        .device_addr(block_out)
        .device_addr(h_post)
        .device_addr(x_hc)
        .device_addr(x_hc_out)
        .scalar_bool(h_res.is_some())
        .device_addr(h_res.unwrap_or(0));

    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(num_wgs_x, m as u32, 1),
        &args,
        None,
        &[],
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
    if hidden <= 0 || (hidden % 32) != 0 || m <= 0 || (out_b.is_some() != h_post_b.is_some()) {
        return Err(L0Error::InvalidArgument(format!(
            "hc_dual_block_inject_with_residual invalid dims: hidden={hidden}, m={m}"
        )));
    }
    let has_res = y_cpu.is_some();
    let has_b = out_b.is_some();
    let chunk64 = (hidden % 64) == 0;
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
    let num_wgs_x = ((num_chunks + local - 1) / local) as u32;

    let mut args = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .scalar_i32(hidden)
        .device_addr(out_a);
    if let Some(res) = y_cpu {
        args = args.device_addr(res);
    }
    args = args
        .device_addr(h_post_a)
        .device_addr(x_hc)
        .device_addr(x_hc_out);
    if let (Some(ob), Some(pb)) = (out_b, h_post_b) {
        args = args.device_addr(ob).device_addr(pb);
    }

    sink.launch_kernel(
        kernel,
        GroupSize::new(local as u32, 1, 1),
        GroupCount::new(num_wgs_x, m as u32, 1),
        &args,
        None,
        &[],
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
    if hidden <= 0 || (hidden % 32) != 0 || m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dhc_4stream_rmsnorm_inject_post invalid dims: hidden={hidden}, m={m}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dhc4StreamRmsnormInjectPost),
        KernelUnit::HcQsaPle,
        || "launch_dhc_4stream_rmsnorm_inject_postERN".to_owned(),
    )?;
    let do_inject = inject_w_f16.is_some() && out_post.is_some();
    let args = LaunchArgs::new()
        .scalar_i32(hidden)
        .device_addr(x_hc)
        .device_addr(hc_norm_w)
        .device_addr(out_normed)
        .scalar_f32(1.0 / (hidden as f32))
        .scalar_f32(eps)
        .scalar_i32(4 * hidden)
        .scalar_bool(do_inject)
        .device_addr(inject_w_f16.unwrap_or(0))
        .device_addr(out_post.unwrap_or(0));

    sink.launch_kernel(
        kernel,
        GroupSize::new(32, 1, 1),
        GroupCount::new(1, m as u32, 1),
        &args,
        None,
        &[],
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
    if lowrank < 0 || up_k_pad <= 0 || lowrank > up_k_pad || (up_k_pad % 16) != 0 || m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dhc_silu_pad invalid dims: lowrank={lowrank}, up_k_pad={up_k_pad}, m={m}"
        )));
    }
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::DhcSiluPad), KernelUnit::HcQsaPle, || {
            "launch_dhc_silu_padERN".to_owned()
        })?;
    let n_chunks = up_k_pad / 16;
    let local = n_chunks.min(16);
    let n_wgs = ((n_chunks + local - 1) / local) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(n_chunks)
        .device_addr(hc_mid)
        .scalar_i32(lowrank)
        .device_addr(hc_mid_pad)
        .scalar_i32(up_k_pad);

    sink.launch_kernel(
        kernel,
        GroupSize::new(local as u32, 1, 1),
        GroupCount::new(n_wgs, m as u32, 1),
        &args,
        None,
        &[],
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
    if hidden <= 0 || (hidden % 32) != 0 || m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dhc_gated_mix invalid dims: hidden={hidden}, m={m}"
        )));
    }
    let kernel =
        catalog.hot_or_find_esimd(Some(HotKernel::DhcGatedMix), KernelUnit::HcQsaPle, || {
            "launch_dhc_gated_mixERN".to_owned()
        })?;
    let n_chunks = hidden / 32;
    let n_wgs = ((n_chunks + 15) / 16) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(n_chunks)
        .scalar_i32(hidden)
        .device_addr(hc_gate)
        .device_addr(hc_normed)
        .device_addr(out_mixed);

    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(n_wgs, m as u32, 1),
        &args,
        None,
        &[],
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
    if hidden <= 0 || (hidden % 32) != 0 || pos < 0 {
        return Err(L0Error::InvalidArgument(format!(
            "real_ple_gate_conv_add invalid dims: hidden={hidden}, pos={pos}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::RealPleGateConvAdd),
        KernelUnit::HcQsaPle,
        || "launch_real_ple_gate_conv_addERN".to_owned(),
    )?;
    let slot_cur = pos % 10;
    let slot_m3 = if pos >= 3 { (pos - 3) % 10 } else { -1 };
    let slot_m6 = if pos >= 6 { (pos - 6) % 10 } else { -1 };
    let slot_m9 = if pos >= 9 { (pos - 9) % 10 } else { -1 };
    let hc_h = 4u64 * (hidden as u64);

    let args = LaunchArgs::new()
        .scalar_i32(hidden)
        .device_addr(ple_key)
        .device_addr(x_hc_inout)
        .device_addr(norm_key_w)
        .device_addr(norm_query_w)
        .device_addr(norm_conv_w)
        .scalar_f32(1.0 / (hidden as f32))
        .scalar_f32(eps)
        .device_addr(ple_val)
        .device_addr(conv_hist)
        .scalar_i32(slot_cur)
        .scalar_u64(hc_h)
        .scalar_i32(slot_m3)
        .scalar_i32(slot_m6)
        .scalar_i32(slot_m9)
        .device_addr(conv_w);

    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(1, 4, 1),
        &args,
        None,
        &[],
    )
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
    if m <= 0 || compress <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "qsa_indexer_prep_qk invalid dims: m={m}, compress={compress}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::QsaIndexerPrepQk),
        KernelUnit::HcQsaPle,
        || "launch_qsa_indexer_prep_qkERN".to_owned(),
    )?;
    let row_stride = 5 * 128;
    let args = LaunchArgs::new()
        .device_addr(q_idx_out.unwrap_or(0))
        .device_addr(qk_f16)
        .scalar_i32(m)
        .scalar_i32(row_stride)
        .device_addr(q_norm.unwrap_or(0))
        .scalar_f32(1.0 / 128.0)
        .scalar_f32(eps)
        .device_addr(k_idx_cache.unwrap_or(0))
        .device_addr(pos_start_dev.unwrap_or(0))
        .scalar_i32(pos_start_imm)
        .scalar_i32(compress)
        .device_addr(k_norm.unwrap_or(0))
        .scalar_f32(1.0 / (compress as f32));

    sink.launch_kernel(
        kernel,
        GroupSize::d1(5),
        GroupCount::d1(1),
        &args,
        None,
        &[],
    )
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
    if m <= 0 || compress <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "qsa_indexer_prep_qk_batched invalid dims: m={m}, compress={compress}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::QsaIndexerPrepQkBatched),
        KernelUnit::HcQsaPle,
        || "launch_qsa_indexer_prep_qk_batchedERN".to_owned(),
    )?;
    let row_stride = 5 * 128;
    let args = LaunchArgs::new()
        .device_addr(q_idx_out.unwrap_or(0))
        .device_addr(q_norm.unwrap_or(0))
        .scalar_i32(m)
        .device_addr(qk_f16)
        .scalar_i32(row_stride)
        .scalar_f32(1.0 / 128.0)
        .scalar_f32(eps)
        .device_addr(k_idx_cache.unwrap_or(0))
        .device_addr(k_norm.unwrap_or(0))
        .device_addr(pos_start_dev.unwrap_or(0))
        .scalar_i32(pos_start_imm)
        .scalar_i32(compress)
        .scalar_f32(1.0 / (compress as f32))
        .device_addr(k_idx_causal_out.unwrap_or(0));

    sink.launch_kernel(
        kernel,
        GroupSize::d1(5),
        GroupCount::d1(1),
        &args,
        None,
        &[],
    )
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
    if params.num_q_heads != 4
        || params.head_dim != 128
        || params.compress <= 0
        || params.budget <= 0
    {
        return Err(L0Error::InvalidArgument(
            "qsa_indexer_score_topk invalid params".into(),
        ));
    }
    let n_kv_imm = params.kv_len;
    let n_bid_imm = (n_kv_imm + params.compress - 1) / params.compress;
    let launch_blocks = if params.max_blocks > 0 {
        params.max_blocks
    } else {
        n_bid_imm
    };
    if launch_blocks <= 0 && step_buf.is_none() {
        return Err(L0Error::InvalidArgument(
            "qsa_indexer_score_topk: kv_len <= 0".into(),
        ));
    }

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

    let score_wgs = ((launch_blocks + 15) / 16) as u32;
    let args1 = LaunchArgs::new()
        .device_addr(step_buf.unwrap_or(0))
        .scalar_i32(n_bid_imm)
        .device_addr(k_idx)
        .device_addr(q_idx)
        .scalar_f32(params.scale)
        .scalar_bool(params.use_relu)
        .device_addr(head_weights.unwrap_or(0))
        .device_addr(scores_scratch);
    sink.launch_kernel(
        score_k,
        GroupSize::d1(16),
        GroupCount::d1(score_wgs),
        &args1,
        None,
        &[],
    )?;

    let args2 = LaunchArgs::new()
        .device_addr(step_buf.unwrap_or(0))
        .scalar_i32(n_kv_imm)
        .scalar_i32(n_bid_imm)
        .scalar_i32(params.budget)
        .device_addr(out_indices)
        .device_addr(out_count.unwrap_or(0))
        .scalar_i32(params.compress)
        .device_addr(scores_scratch);
    sink.launch_kernel(
        radix_k,
        GroupSize::d1(32),
        GroupCount::d1(1),
        &args2,
        None,
        &[],
    )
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
    if m <= 0
        || params.num_q_heads != 4
        || params.head_dim != 128
        || params.compress <= 0
        || params.budget <= 0
        || out_stride < params.budget
    {
        return Err(L0Error::InvalidArgument(
            "qsa_indexer_score_topk_batched invalid params".into(),
        ));
    }
    let max_kv_imm = pos_start_imm + m;
    let max_bid_imm = (max_kv_imm + params.compress - 1) / params.compress;
    let launch_blocks = if params.max_blocks > 0 {
        params.max_blocks
    } else {
        max_bid_imm
    };
    if launch_blocks <= 0 || score_stride < launch_blocks {
        return Err(L0Error::InvalidArgument(format!(
            "qsa_indexer_score_topk_batched invalid launch_blocks={launch_blocks}/score_stride={score_stride}"
        )));
    }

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

    let score_wgs = ((launch_blocks + 15) / 16) as u32;
    // Clang AST capture order for `scores_scratch[row * score_stride + b] = qsa_score_block(..., head_weights, scale, use_relu)`:
    // arg 6 = scores_scratch, arg 7 = score_stride, arg 8 = head_weights, arg 9 = scale, arg 10 = use_relu.
    let args1 = LaunchArgs::new()
        .device_addr(pos_start_dev.unwrap_or(0))
        .scalar_i32(pos_start_imm)
        .scalar_i32(params.compress)
        .device_addr(q_idx)
        .device_addr(k_idx_causal.unwrap_or(0))
        .device_addr(k_idx)
        .device_addr(scores_scratch)
        .scalar_i32(score_stride)
        .device_addr(head_weights.unwrap_or(0))
        .scalar_f32(params.scale)
        .scalar_bool(params.use_relu);
    sink.launch_kernel(
        score_k,
        GroupSize::new(16, 1, 1),
        GroupCount::new(score_wgs, m as u32, 1),
        &args1,
        None,
        &[],
    )?;

    let args2 = LaunchArgs::new()
        .device_addr(pos_start_dev.unwrap_or(0))
        .scalar_i32(pos_start_imm)
        .scalar_i32(params.compress)
        .device_addr(scores_scratch)
        .scalar_i32(score_stride)
        .device_addr(out_indices)
        .scalar_i32(out_stride)
        .scalar_i32(params.budget)
        .device_addr(out_count);
    sink.launch_kernel(
        radix_k,
        GroupSize::d1(32),
        GroupCount::d1(m as u32),
        &args2,
        None,
        &[],
    )
}

/// Dispatches gather-free indirect Sparse head_dim=256 GQA FlashDecoding.
pub fn gqa_sparse_decode_256<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_rot: u64,
    attn_gate: Option<u64>,
    k_pages: u64,
    k_scales: u64,
    v_pages: u64,
    v_scales: u64,
    page_table: u64,
    row_slots: u64,
    row_counts: u64,
    row_slot_stride: i32,
    attn_out: u64,
    m: i32,
    n_heads: i32,
    n_kv_heads: i32,
    gate_type: AttnGateType,
) -> L0Result<()> {
    xedeek_l0::AttnKernels::new(catalog).gqa_sparse_decode_256(
        sink,
        q_rot,
        attn_gate,
        k_pages,
        k_scales,
        v_pages,
        v_scales,
        page_table,
        row_slots,
        row_counts,
        row_slot_stride,
        attn_out,
        m,
        n_heads,
        n_kv_heads,
        gate_type,
        None,
        &[],
    )
}

/// Dispatches gather-free dual-source (VRAM + Host USM) indirect Sparse head_dim=256 GQA FlashDecoding.
pub fn gqa_usm_sparse_decode_256<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_rot: u64,
    attn_gate: Option<u64>,
    k_pages_v: u64,
    k_scales_v: u64,
    v_pages_v: u64,
    v_scales_v: u64,
    page_table_v: u64,
    vram_cap_tokens: i32,
    k_pages_h: u64,
    k_scales_h: u64,
    v_pages_h: u64,
    v_scales_h: u64,
    page_table_h: u64,
    row_slots: u64,
    row_counts: u64,
    row_slot_stride: i32,
    attn_out: u64,
    m: i32,
    n_heads: i32,
    n_kv_heads: i32,
    gate_type: AttnGateType,
) -> L0Result<()> {
    xedeek_l0::AttnKernels::new(catalog).gqa_usm_sparse_decode_256(
        sink,
        q_rot,
        attn_gate,
        k_pages_v,
        k_scales_v,
        v_pages_v,
        v_scales_v,
        page_table_v,
        vram_cap_tokens,
        k_pages_h,
        k_scales_h,
        v_pages_h,
        v_scales_h,
        page_table_h,
        row_slots,
        row_counts,
        row_slot_stride,
        attn_out,
        m,
        n_heads,
        n_kv_heads,
        gate_type,
        None,
        &[],
    )
}

/// Fused planar-split `W4A16_G128` projection for arbitrary `m >= 1` (extending `w4a16_linear_split`).
pub fn w4a16_linear_split_ext<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    qweight: u64,
    scales: u64,
    mut y0: u64,
    mut n0: i32,
    mut y1: u64,
    mut n1: i32,
    mut y2: u64,
    mut n2: i32,
    m: i32,
    k: i32,
) -> L0Result<()> {
    if m <= 8 {
        return xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear_split(
            sink,
            x,
            qweight,
            scales,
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
        );
    }
    if n0 <= 0
        || n1 < 0
        || n2 < 0
        || (n0 % 16) != 0
        || (n1 % 16) != 0
        || (n2 % 16) != 0
        || (k % 128) != 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "w4a16_linear_split_ext invalid dims: m={m}, n0={n0}, n1={n1}, n2={n2}, k={k}"
        )));
    }
    if n1 == 0 && n2 == 0 {
        return xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
            sink,
            x,
            qweight,
            scales,
            y0,
            m,
            n0,
            k,
            None,
            None,
            &[],
        );
    }
    if n1 == 0 {
        y1 = y2;
        n1 = n2;
        y2 = 0;
        n2 = 0;
    }
    let _ = &mut n0;
    let n = n0 + n1 + n2;
    let split = PlanarSplit3::new(y0, n0, y1, n1, y2, n2);
    let _ = &mut y0;
    let num_n_tiles = n / 16;
    let num_k_groups = k / 128;

    if m >= 32 {
        let kernel = catalog.hot_or_find_esimd(
            Some(HotKernel::W4a16DpasPrefillSlm { split: true }),
            KernelUnit::W4a16Gemv,
            || "launch_w4a16_dpas_prefill_slmILb1EE".to_owned(),
        )?;
        let num_m_wgs = (m + 127) / 128;
        let num_n_wgs = (num_n_tiles + 7) / 8;
        let total_wgs = (num_m_wgs * num_n_wgs) as u32;
        let args = LaunchArgs::new()
            .scalar_i32(num_n_wgs)
            .scalar_i32(num_m_wgs)
            .scalar_i32(num_n_tiles)
            .scalar_i32(m)
            .scalar_i32(k)
            .scalar_i32(num_k_groups)
            .device_addr(scales)
            .device_addr(qweight)
            .device_addr(x)
            .scalar_i32(num_k_groups * 4)
            .pod_bytes(&split.to_le_bytes());
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(32),
            GroupCount::d1(total_wgs),
            &args,
            None,
            &[],
        );
    }

    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::W4a16DpasPrefill { split: true }),
        KernelUnit::W4a16Gemv,
        || "launch_w4a16_dpas_prefillILb1EE".to_owned(),
    )?;
    let m_blocks = ((m + 7) / 8) as u32;
    let global_n_wgs = ((num_n_tiles + 15) / 16) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(num_n_tiles)
        .scalar_i32(m)
        .scalar_i32(num_k_groups)
        .device_addr(qweight)
        .device_addr(x)
        .scalar_i32(k)
        .device_addr(scales)
        .pod_bytes(&split.to_le_bytes());
    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(global_n_wgs, m_blocks, 1),
        &args,
        None,
        &[],
    )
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
        return w4a16_linear_split_ext(
            catalog,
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

/// Dispatches Flash-Next QSA input projections (`qkv`, optional `attn_gate`, optional `idx_qk`)
/// on any [`ComputeSink`], preserving the fused W4A16 3-way split when `dl.qkv_quant == W4A16G128`.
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
    if dl.qkv_quant == WeightQuant::W4A16G128 {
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
        w4a16_linear_split_ext(
            catalog,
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
        )?;
    } else if dl.qkv_quant == WeightQuant::Nvfp4G16 {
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
    } else {
        dispatch_linear_f16(
            catalog,
            sink,
            dl.qkv_quant,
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
    use crate::lm_head::{dispatch_linear_f16, dispatch_qkv_nvfp4_arena, WeightQuant};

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
        if has_gate && !dl.qsa_gate_concat {
            dispatch_linear_f16(
                catalog,
                list,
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
                list,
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
        return Ok(());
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
