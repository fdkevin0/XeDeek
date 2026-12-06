//! Level Zero `.zebin` kernel dispatch wrappers for DFlash2 drafter (`KernelUnit::Dflash2`)
//! and Target speculative verify/rollback kernels (`moe_build_batch_hot_meta_dev`,
//! `gdn_restore_and_replay_36l`).

use xedeek_l0::{
    ComputeSink, GroupCount, GroupSize, HotKernel, KernelCatalog, KernelUnit, L0Error, L0Result,
    LaunchArgs,
};

const DFLASH2_HEAD_DIM: i32 = 128;
const DFLASH2_CONV_GROUP: i32 = 16;
const DFLASH2_TOPK: i32 = 16;
const DFLASH2_TOPK_BLOCKS: u32 = 32;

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
    if m <= 0 || n_kv_heads <= 0 || kv_ring_cap < 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_kv_append invalid: m={m}, n_kv={n_kv_heads}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2KvAppend),
        KernelUnit::Dflash2,
        || "launch_dflash2_kv_appendERN".to_owned(),
    )?;
    let kv_dim = n_kv_heads * DFLASH2_HEAD_DIM;
    let ring_mask = if kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0 {
        kv_ring_cap - 1
    } else {
        0
    };
    let args = LaunchArgs::new()
        .scalar_i32(pos_start)
        .scalar_i32(ring_mask)
        .scalar_i32(kv_ring_cap)
        .scalar_i32(kv_dim)
        .scalar_i32(n_kv_heads)
        .device_addr(kv_in)
        .device_addr(k_norm.unwrap_or(0))
        .device_addr(rope_lo.unwrap_or(0))
        .device_addr(rope_hi.unwrap_or(0))
        .scalar_f32(rms_eps)
        .device_addr(k_ctx)
        .device_addr(v_ctx);
    sink.launch_kernel(
        kernel,
        GroupSize::new(1, 1, 1),
        GroupCount::new(n_kv_heads as u32, m as u32, 1),
        &args,
        None,
        &[],
    )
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
    if m <= 0 || hidden < 64 || (hidden % 64) != 0 || hidden > 8192 {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_rmsnorm_f32_to_f16 invalid: m={m}, hidden={hidden}"
        )));
    }
    let (idx, threads, max_chunks) = if hidden <= 2048 {
        (0, 32, 1)
    } else if hidden <= 4096 {
        (1, 64, 1)
    } else {
        (2, 64, 2)
    };
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2RmsnormF32ToF16 { idx }),
        KernelUnit::Dflash2,
        || format!("launch_dflash2_rmsnorm_f32_to_f16_fastILi{threads}ELi{max_chunks}EE"),
    )?;
    let args = LaunchArgs::new()
        .device_addr(x_f32)
        .scalar_i32(hidden)
        .device_addr(out_f16)
        .scalar_i32(hidden / 64)
        .device_addr(weight)
        .scalar_f32(1.0 / (hidden as f32))
        .scalar_f32(eps);
    sink.launch_kernel(
        kernel,
        GroupSize::new(threads as u32, 1, 1),
        GroupCount::new(1, m as u32, 1),
        &args,
        None,
        &[],
    )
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
    if !(1..=8).contains(&block_size) || hidden < 256 || (hidden % 256) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_fused_conv_proj_prep invalid: B={block_size}, hidden={hidden}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedConvProjPrep {
            b_idx: (block_size - 1) as usize,
        }),
        KernelUnit::Dflash2,
        || format!("launch_dflash2_fused_conv_proj_prep_implILi{block_size}EE"),
    )?;
    let num_groups = hidden / DFLASH2_CONV_GROUP;
    let ng_tiles = num_groups / 16;
    let args = LaunchArgs::new()
        .scalar_i32(ng_tiles)
        .scalar_i32(hidden)
        .scalar_i32(hidden / 128)
        .device_addr(conv_proj_w)
        .device_addr(norm_x)
        .device_addr(conv_proj_s)
        .scalar_i32(num_groups)
        .device_addr(out_delta_kernels)
        .device_addr(conv_base)
        .device_addr(out_conv_f16);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(32),
        GroupCount::d1((3 * ng_tiles) as u32),
        &args,
        None,
        &[],
    )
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
    if !(1..=8).contains(&block_size) || hidden < 256 || (hidden % 256) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_fused_rmsnorm_conv_prep invalid: B={block_size}, hidden={hidden}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedRmsnormConvPrep {
            b_idx: (block_size - 1) as usize,
        }),
        KernelUnit::Dflash2,
        || format!("launch_dflash2_fused_rmsnorm_conv_prep_implILi{block_size}EE"),
    )?;
    let num_groups = hidden / DFLASH2_CONV_GROUP;
    let ng_tiles = num_groups / 16;
    let args = LaunchArgs::new()
        .scalar_i32(ng_tiles)
        .scalar_i32(hidden)
        .scalar_i32(hidden / 64)
        .device_addr(residual_f32)
        .scalar_f32(1.0 / (hidden as f32))
        .scalar_f32(eps)
        .scalar_i32(hidden / 128)
        .device_addr(cpw)
        .device_addr(norm_w)
        .device_addr(cps)
        .scalar_i32(num_groups)
        .device_addr(out_delta_kernels)
        .device_addr(cb)
        .scalar_bool(out_norm_f16.is_some())
        .device_addr(out_norm_f16.unwrap_or(0))
        .device_addr(out_conv_f16);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(32),
        GroupCount::d1((3 * ng_tiles) as u32),
        &args,
        None,
        &[],
    )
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
    if !(1..=16).contains(&block_size)
        || n_heads <= 0
        || n_kv_heads <= 0
        || (n_heads % n_kv_heads) != 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_fused_qkv_bidir_attn_dev invalid: B={block_size}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2FusedQkvBidirAttnDev),
        KernelUnit::Dflash2,
        || "launch_dflash2_fused_qkv_bidir_attn_devERN".to_owned(),
    )?;
    let q_dim = n_heads * DFLASH2_HEAD_DIM;
    let kv_dim = n_kv_heads * DFLASH2_HEAD_DIM;
    let eff_window = if kv_ring_cap > 0 {
        if sliding_window > 0 && sliding_window < kv_ring_cap {
            sliding_window
        } else {
            kv_ring_cap
        }
    } else {
        sliding_window
    };
    let ring_mask = if kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0 {
        kv_ring_cap - 1
    } else {
        0
    };
    let args = LaunchArgs::new()
        .scalar_i32(n_heads / n_kv_heads)
        .device_addr(pos_ctx_dev)
        .scalar_i32(eff_window)
        .scalar_bool(causal_block)
        .scalar_i32(block_size)
        .device_addr(qkv)
        .scalar_i32(q_dim + 2 * kv_dim)
        .device_addr(q_norm.unwrap_or(0))
        .device_addr(rope_lo.unwrap_or(0))
        .device_addr(rope_hi.unwrap_or(0))
        .scalar_f32(rms_eps)
        .scalar_f32(1.0f32 / (DFLASH2_HEAD_DIM as f32).sqrt())
        .scalar_i32(ring_mask)
        .scalar_i32(kv_ring_cap)
        .scalar_i32(n_kv_heads)
        .device_addr(k_ctx.unwrap_or(0))
        .device_addr(v_ctx.unwrap_or(0))
        .scalar_i32(q_dim)
        .scalar_i32(kv_dim)
        .device_addr(k_norm.unwrap_or(0))
        .scalar_i32(n_heads)
        .device_addr(attn_out);
    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(block_size as u32, n_heads as u32, 1),
        &args,
        None,
        &[],
    )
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
    let eff_norm_rows = if norm_rows < 0 {
        block_size - norm_row_offset
    } else {
        norm_rows
    };
    if !(1..=16).contains(&block_size) || hidden < 64 || (hidden % 64) != 0 || hidden > 8192 {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_fused_conv_finish_rmsnorm invalid: B={block_size}, hidden={hidden}"
        )));
    }
    let (idx, threads, max_chunks) = if hidden <= 2048 {
        (0, 32, 1)
    } else if hidden <= 4096 {
        (1, 64, 1)
    } else {
        (2, 64, 2)
    };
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
    let mut args = LaunchArgs::new().scalar_i32(hidden);
    if has_conv {
        args = args.scalar_i32(hidden / DFLASH2_CONV_GROUP);
    }
    args = args
        .scalar_i32(norm_row_offset)
        .scalar_i32(eff_norm_rows)
        .scalar_i32(hidden / 64)
        .device_addr(x_in);
    if let (Some(bk), Some(dk)) = (base_kernel_finish, delta_kernels) {
        args = args.device_addr(bk).device_addr(dk);
    }
    args = args
        .device_addr(residual_f32)
        .device_addr(norm_w)
        .scalar_f32(1.0 / (hidden as f32))
        .scalar_f32(eps)
        .device_addr(out_norm_f16);
    sink.launch_kernel(
        kernel,
        GroupSize::new(threads as u32, 1, 1),
        GroupCount::new(1, block_size as u32, 1),
        &args,
        None,
        &[],
    )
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
    if !(1..=16).contains(&block_size) || vocab < DFLASH2_TOPK {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_topk_candidates invalid: B={block_size}, vocab={vocab}"
        )));
    }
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
    let args1 = LaunchArgs::new()
        .device_addr(logits)
        .scalar_i32(vocab)
        .device_addr(scratch_vals)
        .device_addr(scratch_ids);
    sink.launch_kernel(
        stage1,
        GroupSize::new(16, 1, 1),
        GroupCount::new(DFLASH2_TOPK_BLOCKS, block_size as u32, 1),
        &args1,
        None,
        &[],
    )?;
    let args2 = LaunchArgs::new()
        .device_addr(scratch_vals)
        .device_addr(scratch_ids)
        .device_addr(draft_vocab_map.unwrap_or(0))
        .device_addr(out_vals)
        .device_addr(out_ids);
    sink.launch_kernel(
        stage2,
        GroupSize::new(16, 1, 1),
        GroupCount::new(1, block_size as u32, 1),
        &args2,
        None,
        &[],
    )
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
    if !(1..=16).contains(&steps) || rank <= 0 || hidden < 64 || (hidden % 64) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dflash2_selector_gates invalid: steps={steps}, rank={rank}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Dflash2SelectorGates),
        KernelUnit::Dflash2,
        || "launch_dflash2_selector_gatesERN".to_owned(),
    )?;
    let args = LaunchArgs::new()
        .scalar_i32(rank)
        .device_addr(h_proj)
        .scalar_i32(hidden)
        .scalar_i32(steps)
        .device_addr(final_hidden)
        .device_addr(out_gates);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(((rank + 15) / 16) as u32),
        &args,
        None,
        &[],
    )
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
    if !(1..=8).contains(&m) || !(1..=16).contains(&top_k) {
        return Err(L0Error::InvalidArgument(format!(
            "moe_build_batch_hot_meta_dev invalid: m={m}, top_k={top_k}"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::MoeBuildBatchHotMetaDev),
        KernelUnit::MoeW4a16,
        || "launch_moe_build_batch_hot_meta_devERN".to_owned(),
    )?;
    let args = LaunchArgs::new()
        .scalar_i32(m)
        .scalar_i32(top_k)
        .device_addr(d_k_eff.unwrap_or(0))
        .device_addr(d_routed_ids)
        .device_addr(d_routed_wts)
        .device_addr(d_slot_table_layer)
        .device_addr(d_out_meta);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(32),
        GroupCount::d1(1),
        &args,
        None,
        &[],
    )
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
    if num_layers <= 0 || !(0..=8).contains(&n_valid) || (n_valid > 0 && replay_max_m < n_valid) {
        return Err(L0Error::InvalidArgument(format!(
            "gdn_restore_and_replay_36l invalid: n_valid={n_valid}"
        )));
    }
    let q_dim = (num_k_heads as u64) * 128;
    let v_dim = (num_v_heads as u64) * 128;
    let channels = 2 * q_dim + v_dim;
    if n_valid == 0 {
        return xedeek_l0::GdnKernels::new(catalog).gdn_state_copy(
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
    let args = LaunchArgs::new()
        .scalar_i32(num_v_heads)
        .scalar_i32(num_v_heads / num_k_heads)
        .scalar_u64(channels)
        .scalar_i32(replay_max_m)
        .scalar_i32(n_valid)
        .device_addr(d_layer_weights)
        .device_addr(conv_snap)
        .device_addr(conv_base)
        .device_addr(replay_qkv)
        .scalar_i32(slot_src[0])
        .scalar_i32(slot_src[1])
        .scalar_i32(slot_src[2])
        .scalar_i32(slot_src[3])
        .scalar_i32((channels / 64) as i32)
        .scalar_u64(q_dim)
        .scalar_i32(pos_start)
        .scalar_f32(eps)
        .device_addr(replay_a)
        .device_addr(replay_b)
        .device_addr(rec_snap)
        .device_addr(rec_base);
    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(1, (num_layers * num_v_heads) as u32, 1),
        &args,
        None,
        &[],
    )
}
