//! Level Zero `.zebin` kernel dispatch wrappers for DFlash2 drafter (`KernelUnit::Dflash2`)
//! and Target speculative verify/rollback kernels (`moe_build_batch_hot_meta_dev`,
//! `gdn_restore_and_replay_36l`).

use xedeek_l0::{
    ensure_l0_arg, launch_args, ComputeSink, GdnKernels, HotKernel, KernelCatalog, KernelUnit,
    L0Result,
};

const DFLASH2_HEAD_DIM: i32 = 128;
const DFLASH2_CONV_GROUP: i32 = 16;
const DFLASH2_TOPK: i32 = 16;
const DFLASH2_TOPK_BLOCKS: u32 = 32;

#[inline]
fn dflash2_rms_tier(hidden: i32) -> (usize, i32, i32) {
    match hidden {
        ..=2048 => (0, 32, 1),
        2049..=4096 => (1, 64, 1),
        _ => (2, 64, 2),
    }
}

#[inline]
fn power_of_two_mask(cap: i32) -> i32 {
    if cap > 0 && (cap & (cap - 1)) == 0 {
        cap - 1
    } else {
        0
    }
}

/// Appends `m` projected context K/V rows into per-layer circular `k_ctx`/`v_ctx` buffers.
pub fn dflash2_kv_append<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    kv_in: u64,
    k_norm: Option<u64>,
    rope_lo: Option<u64>,
    rope_hi: Option<u64>,
    k_ctx: u64,
    v_ctx: u64,
    m: i32,
    pos_start: i32,
    n_kv_heads: i32,
    kv_ring_cap: i32,
    rms_eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && n_kv_heads > 0 && kv_ring_cap >= 0,
        "dflash2_kv_append invalid: m={m}, n_kv={n_kv_heads}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2KvAppend),
        KernelUnit::Dflash2,
        || "launch_dflash2_kv_appendERN".to_owned(),
    )?;
    let args = launch_args![
        i32: pos_start, i32: power_of_two_mask(kv_ring_cap), i32: kv_ring_cap,
        i32: n_kv_heads * DFLASH2_HEAD_DIM, i32: n_kv_heads, ptr: kv_in, opt: k_norm,
        opt: rope_lo, opt: rope_hi, f32: rms_eps, ptr: k_ctx, ptr: v_ctx,
    ];
    sink.exec_2d(kernel, (1, 1), (n_kv_heads as u32, m as u32), &args)
}

/// FP32 residual -> FP16 RMSNorm (`launch_dflash2_rmsnorm_f32_to_f16_fast`).
pub fn dflash2_rmsnorm_f32_to_f16<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_f32: u64,
    weight: u64,
    out_f16: u64,
    m: i32,
    hidden: i32,
    eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && (64..=8192).contains(&hidden) && (hidden % 64) == 0,
        "dflash2_rmsnorm_f32_to_f16 invalid: m={m}, hidden={hidden}"
    );
    let (idx, threads, max_chunks) = dflash2_rms_tier(hidden);
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2RmsnormF32ToF16 { idx }),
        KernelUnit::Dflash2,
        || format!("launch_dflash2_rmsnorm_f32_to_f16_fastILi{threads}ELi{max_chunks}EE"),
    )?;
    let args = launch_args![
        ptr: x_f32, i32: hidden, ptr: out_f16, i32: hidden / 64, ptr: weight,
        f32: 1.0 / (hidden as f32), f32: eps,
    ];
    sink.exec_2d(kernel, (threads as u32, 1), (1, m as u32), &args)
}

/// Fused dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`, `block_size <= 8`).
pub fn dflash2_fused_conv_proj_prep<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    norm_x: u64,
    conv_base: u64,
    conv_proj_w: u64,
    conv_proj_s: u64,
    out_delta_kernels: u64,
    out_conv_f16: u64,
    block_size: i32,
    hidden: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=8).contains(&block_size) && hidden >= 256 && (hidden % 256) == 0,
        "dflash2_fused_conv_proj_prep invalid: B={block_size}, hidden={hidden}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedConvProjPrep {
            b_idx: (block_size - 1) as usize,
        }),
        KernelUnit::Dflash2,
        || format!("launch_dflash2_fused_conv_proj_prep_implILi{block_size}EE"),
    )?;
    let num_groups = hidden / DFLASH2_CONV_GROUP;
    let ng_tiles = num_groups / 16;
    let args = launch_args![
        i32: ng_tiles, i32: hidden, i32: hidden / 128, ptr: conv_proj_w, ptr: norm_x,
        ptr: conv_proj_s, i32: num_groups, ptr: out_delta_kernels, ptr: conv_base, ptr: out_conv_f16,
    ];
    sink.exec_1d(kernel, 32, (3 * ng_tiles) as u32, &args)
}

/// Fused FP32->FP16 RMSNorm + dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`).
pub fn dflash2_fused_rmsnorm_conv_prep<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    residual_f32: u64,
    norm_w: u64,
    conv_base: Option<u64>,
    conv_proj_w: Option<u64>,
    conv_proj_s: Option<u64>,
    out_delta_kernels: u64,
    out_conv_f16: u64,
    block_size: i32,
    hidden: i32,
    eps: f32,
    out_norm_f16: Option<u64>,
) -> L0Result<()> {
    let (Some(cb), Some(cpw), Some(cps)) = (conv_base, conv_proj_w, conv_proj_s) else {
        return dflash2_rmsnorm_f32_to_f16(
            catalog,
            sink,
            residual_f32,
            norm_w,
            out_conv_f16,
            block_size,
            hidden,
            eps,
        );
    };
    if let Some(norm_out) = out_norm_f16.filter(|&p| p != out_conv_f16) {
        dflash2_rmsnorm_f32_to_f16(
            catalog,
            sink,
            residual_f32,
            norm_w,
            norm_out,
            block_size,
            hidden,
            eps,
        )?;
        return dflash2_fused_conv_proj_prep(
            catalog,
            sink,
            norm_out,
            cb,
            cpw,
            cps,
            out_delta_kernels,
            out_conv_f16,
            block_size,
            hidden,
        );
    }
    ensure_l0_arg!(
        (1..=8).contains(&block_size) && hidden >= 256 && (hidden % 256) == 0,
        "dflash2_fused_rmsnorm_conv_prep invalid: B={block_size}, hidden={hidden}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedRmsnormConvPrep {
            b_idx: (block_size - 1) as usize,
        }),
        KernelUnit::Dflash2,
        || format!("launch_dflash2_fused_rmsnorm_conv_prep_implILi{block_size}EE"),
    )?;
    let num_groups = hidden / DFLASH2_CONV_GROUP;
    let ng_tiles = num_groups / 16;
    let args = launch_args![
        i32: ng_tiles, i32: hidden, i32: hidden / 64, ptr: residual_f32, f32: 1.0 / (hidden as f32),
        f32: eps, i32: hidden / 128, ptr: cpw, ptr: norm_w, ptr: cps, i32: num_groups,
        ptr: out_delta_kernels, ptr: cb, bool: out_norm_f16.is_some(), opt: out_norm_f16, ptr: out_conv_f16,
    ];
    sink.exec_1d(kernel, 32, (3 * ng_tiles) as u32, &args)
}

/// Fused interleaved-QKV prep (QK-norm + 2D factored RoPE) + bidirectional/causal block attention.
pub fn dflash2_fused_qkv_bidir_attn_dev<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qkv: u64,
    q_norm: Option<u64>,
    k_norm: Option<u64>,
    rope_lo: Option<u64>,
    rope_hi: Option<u64>,
    k_ctx: Option<u64>,
    v_ctx: Option<u64>,
    attn_out: u64,
    pos_ctx_dev: u64,
    block_size: i32,
    n_heads: i32,
    n_kv_heads: i32,
    sliding_window: i32,
    causal_block: bool,
    kv_ring_cap: i32,
    rms_eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=16).contains(&block_size)
            && n_heads > 0
            && n_kv_heads > 0
            && (n_heads % n_kv_heads) == 0,
        "dflash2_fused_qkv_bidir_attn_dev invalid: B={block_size}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedQkvBidirAttnDev),
        KernelUnit::Dflash2,
        || "launch_dflash2_fused_qkv_bidir_attn_devERN".to_owned(),
    )?;
    let (q_dim, kv_dim) = (n_heads * DFLASH2_HEAD_DIM, n_kv_heads * DFLASH2_HEAD_DIM);
    let eff_window = if kv_ring_cap > 0 && (sliding_window <= 0 || sliding_window >= kv_ring_cap) {
        kv_ring_cap
    } else {
        sliding_window
    };
    let args = launch_args![
        i32: n_heads / n_kv_heads, ptr: pos_ctx_dev, i32: eff_window, bool: causal_block,
        i32: block_size, ptr: qkv, i32: q_dim + 2 * kv_dim, opt: q_norm, opt: rope_lo, opt: rope_hi,
        f32: rms_eps, f32: 1.0f32 / (DFLASH2_HEAD_DIM as f32).sqrt(), i32: power_of_two_mask(kv_ring_cap),
        i32: kv_ring_cap, i32: n_kv_heads, opt: k_ctx, opt: v_ctx, i32: q_dim, i32: kv_dim,
        opt: k_norm, i32: n_heads, ptr: attn_out,
    ];
    sink.exec_2d(kernel, (16, 1), (block_size as u32, n_heads as u32), &args)
}

/// Fused causal conv finish (`side=1`) + FP32 residual add + next RMSNorm.
pub fn dflash2_fused_conv_finish_rmsnorm<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_in: u64,
    base_kernel_finish: Option<u64>,
    delta_kernels: Option<u64>,
    residual_f32: u64,
    norm_w: u64,
    out_norm_f16: u64,
    block_size: i32,
    hidden: i32,
    eps: f32,
    norm_row_offset: i32,
    norm_rows: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=16).contains(&block_size) && (64..=8192).contains(&hidden) && (hidden % 64) == 0,
        "dflash2_fused_conv_finish_rmsnorm invalid: B={block_size}, hidden={hidden}"
    );
    let eff_norm_rows = if norm_rows < 0 {
        block_size - norm_row_offset
    } else {
        norm_rows
    };
    let (idx, threads, max_chunks) = dflash2_rms_tier(hidden);
    let has_conv = base_kernel_finish.is_some() && delta_kernels.is_some();
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedConvFinishRmsnorm { idx, has_conv }),
        KernelUnit::Dflash2,
        || {
            format!(
                "launch_dflash2_fused_conv_finish_rmsnorm_fastILi{threads}ELi{max_chunks}ELb{}EE",
                usize::from(has_conv)
            )
        },
    )?;
    let args = launch_args![
        i32: hidden,
        if has_conv => { i32: hidden / DFLASH2_CONV_GROUP },
        i32: norm_row_offset, i32: eff_norm_rows, i32: hidden / 64, ptr: x_in,
        if has_conv => { opt: base_kernel_finish, opt: delta_kernels },
        ptr: residual_f32, ptr: norm_w, f32: 1.0 / (hidden as f32), f32: eps, ptr: out_norm_f16,
    ];
    sink.exec_2d(kernel, (threads as u32, 1), (1, block_size as u32), &args)
}

/// Per-position Top-16 candidate extractor for FP16 (`is_f16=true`) or FP32 (`is_f16=false`) logits.
pub fn dflash2_topk_candidates<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    is_f16: bool,
    logits: u64,
    out_vals: u64,
    out_ids: u64,
    draft_vocab_map: Option<u64>,
    scratch_vals: u64,
    scratch_ids: u64,
    block_size: i32,
    vocab: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=16).contains(&block_size) && vocab >= DFLASH2_TOPK,
        "dflash2_topk_candidates invalid: B={block_size}, vocab={vocab}"
    );
    let fn_pat = if is_f16 {
        "launch_dflash2_topk_candidates_f16ERN"
    } else {
        "launch_dflash2_topk_candidatesERN"
    };
    let stage1 = catalog.hot_or_find(
        Some(HotKernel::Dflash2TopkCandidatesStage1 { is_f16 }),
        KernelUnit::Dflash2,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains(fn_pat)
                && !k.name().ends_with("0_")
        },
    )?;
    let stage2 = catalog.hot_or_find(
        Some(HotKernel::Dflash2TopkCandidatesStage2 { is_f16 }),
        KernelUnit::Dflash2,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains(fn_pat)
                && k.name().ends_with("0_")
        },
    )?;
    let args1 = launch_args![ptr: logits, i32: vocab, ptr: scratch_vals, ptr: scratch_ids];
    sink.exec_2d(
        stage1,
        (16, 1),
        (DFLASH2_TOPK_BLOCKS, block_size as u32),
        &args1,
    )?;
    let args2 = launch_args![ptr: scratch_vals, ptr: scratch_ids, opt: draft_vocab_map, ptr: out_vals, ptr: out_ids];
    sink.exec_2d(stage2, (16, 1), (1, block_size as u32), &args2)
}

/// GPU selector gate projection: `gates[t, r] = dot(final_hidden[t, :], h_proj[r, :])`.
pub fn dflash2_selector_gates<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    final_hidden: u64,
    h_proj: u64,
    out_gates: u64,
    steps: i32,
    rank: i32,
    hidden: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=16).contains(&steps) && rank > 0 && hidden >= 64 && (hidden % 64) == 0,
        "dflash2_selector_gates invalid: steps={steps}, rank={rank}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2SelectorGates),
        KernelUnit::Dflash2,
        || "launch_dflash2_selector_gatesERN".to_owned(),
    )?;
    let args = launch_args![i32: rank, ptr: h_proj, i32: hidden, i32: steps, ptr: final_hidden, ptr: out_gates];
    sink.exec_1d(kernel, 16, ((rank + 15) / 16) as u32, &args)
}

/// Device-side `M=1..8` hot-expert batch grouping into `DeviceHotBatchMeta`.
pub fn moe_build_batch_hot_meta_dev<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    d_routed_ids: u64,
    d_routed_wts: u64,
    d_k_eff: Option<u64>,
    d_slot_table_layer: u64,
    d_out_meta: u64,
    m: i32,
    top_k: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=8).contains(&m) && (1..=16).contains(&top_k),
        "moe_build_batch_hot_meta_dev invalid: m={m}, top_k={top_k}"
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::MoeBuildBatchHotMetaDev),
        KernelUnit::MoeW4a16,
        || "launch_moe_build_batch_hot_meta_devERN".to_owned(),
    )?;
    let args = launch_args![
        i32: m, i32: top_k, opt: d_k_eff, ptr: d_routed_ids, ptr: d_routed_wts,
        ptr: d_slot_table_layer, ptr: d_out_meta,
    ];
    sink.exec_1d(kernel, 32, 1, &args)
}

/// Single-launch 36-layer GDN snapshot restore + `n_valid` replay (`n_valid in 0..=8`).
pub fn gdn_restore_and_replay_36l<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    conv_snap: u64,
    rec_snap: u64,
    conv_base: u64,
    rec_base: u64,
    replay_qkv: u64,
    replay_a: u64,
    replay_b: u64,
    d_layer_weights: u64,
    num_layers: i32,
    n_valid: i32,
    replay_max_m: i32,
    pos_start: i32,
    num_k_heads: i32,
    num_v_heads: i32,
    eps: f32,
) -> L0Result<()> {
    ensure_l0_arg!(
        num_layers > 0 && (0..=8).contains(&n_valid) && (n_valid == 0 || replay_max_m >= n_valid),
        "gdn_restore_and_replay_36l invalid: n_valid={n_valid}"
    );
    let q_dim = (num_k_heads as u64) * 128;
    let channels = 2 * q_dim + (num_v_heads as u64) * 128;
    if n_valid == 0 {
        return GdnKernels::new(catalog).gdn_state_copy(
            sink,
            Some(conv_snap),
            Some(rec_snap),
            Some(conv_base),
            Some(rec_base),
            num_layers * (channels as i32),
            num_layers * num_v_heads,
            128,
            None,
            &[],
        );
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::GdnRestoreAndReplay36l),
        KernelUnit::GatedDeltanet,
        || "launch_gdn_restore_and_replay_36l_implILb1EE".to_owned(),
    )?;
    let mut slot_src = [-1i32; 4];
    for tok in (n_valid - 4).max(0)..n_valid {
        slot_src[((pos_start + tok) & 3) as usize] = tok;
    }
    let args = launch_args![
        i32: num_v_heads, i32: num_v_heads / num_k_heads, u64: channels, i32: replay_max_m,
        i32: n_valid, ptr: d_layer_weights, ptr: conv_snap, ptr: conv_base, ptr: replay_qkv,
        i32: slot_src[0], i32: slot_src[1], i32: slot_src[2], i32: slot_src[3],
        i32: (channels / 64) as i32, u64: q_dim, i32: pos_start, f32: eps,
        ptr: replay_a, ptr: replay_b, ptr: rec_snap, ptr: rec_base,
    ];
    sink.exec_2d(
        kernel,
        (16, 1),
        (1, (num_layers * num_v_heads) as u32),
        &args,
    )
}
