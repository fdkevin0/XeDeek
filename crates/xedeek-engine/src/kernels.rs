//! Cross-architecture Level Zero `.zebin` ESIMD and DPAS kernel dispatch wrappers
//! shared across `flash_next`, `hybrid_moe`, `qwen3_dense`, `qwen38_dense`, `dflash2`, and `inkling`.

use xedeek_l0::{
    AttnGateType, ComputeSink, GroupCount, GroupSize, HotKernel, Kernel, KernelCatalog, KernelUnit,
    L0Error, L0Result, LaunchArgs, ZeArgKind, ZeArgSchema,
};

/// Fused `W4A16_G128` shared-expert `SiLU(gate) * up` GEMM/GEMV for arbitrary `m >= 1`.
pub fn fused_w4a16_gate_up_silu<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    qw_interleaved: u64,
    sc_interleaved: u64,
    out_mid: u64,
    m: i32,
    inter: i32,
    hidden: i32,
) -> L0Result<()> {
    if m <= 0 || inter <= 0 || (inter % 16) != 0 || hidden <= 0 || (hidden % 128) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "fused_w4a16_gate_up_silu invalid dims: m={m}, inter={inter}, hidden={hidden}"
        )));
    }
    let num_kg = hidden / 128;
    let num_tiles = inter / 16;

    if m == 1 {
        let mut sk = if inter <= 512 && num_kg >= 16 { 16 } else { 8 };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        let hot =
            HotKernel::silu_m1_sk_idx(sk).map(|sk_idx| HotKernel::FusedGateUpSiluM1 { sk_idx });
        let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
            format!("launch_fused_gate_up_silu_m1ILi{sk}EE")
        })?;
        let wg_tiles = if sk <= 4 { 32 / sk } else { 16 / sk };
        let local = (wg_tiles * sk) as u32;
        let num_wgs = ((num_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let args = LaunchArgs::new()
            .scalar_i32(num_kg)
            .scalar_i32(num_tiles)
            .device_addr(x)
            .device_addr(qw_interleaved)
            .device_addr(sc_interleaved)
            .device_addr(out_mid);
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            None,
            &[],
        );
    }

    if m <= 8 {
        if m == 2 && inter <= 512 && num_kg >= 16 {
            let kernel = catalog.hot_or_find_esimd(
                Some(HotKernel::FusedGateUpSiluVerifyM2Sk16),
                KernelUnit::W4a16Gemv,
                || "launch_fused_gate_up_silu_verify_slmILi2ELi16EE".to_owned(),
            )?;
            let args = LaunchArgs::new()
                .scalar_i32(num_kg)
                .scalar_i32(num_tiles)
                .device_addr(qw_interleaved)
                .device_addr(x)
                .scalar_i32(hidden)
                .device_addr(sc_interleaved)
                .device_addr(out_mid)
                .scalar_i32(inter);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(16),
                GroupCount::d1(num_tiles as u32),
                &args,
                None,
                &[],
            );
        }
        let mut sk = 8;
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        if sk == 8 || sk == 4 {
            let hot = Some(HotKernel::FusedGateUpSiluVerify {
                m_idx: (m - 2) as usize,
                sk8: sk == 8,
            });
            let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
                format!("launch_fused_gate_up_silu_verify_slmILi{m}ELi{sk}EE")
            })?;
            let wg_tiles = if sk <= 4 { 16 / sk } else { 2 };
            let local = (wg_tiles * sk) as u32;
            let num_wgs = ((num_tiles + wg_tiles - 1) / wg_tiles) as u32;
            let args = LaunchArgs::new()
                .scalar_i32(num_kg)
                .scalar_i32(num_tiles)
                .device_addr(qw_interleaved)
                .device_addr(x)
                .scalar_i32(hidden)
                .device_addr(sc_interleaved)
                .device_addr(out_mid)
                .scalar_i32(inter);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(local),
                GroupCount::d1(num_wgs),
                &args,
                None,
                &[],
            );
        }
    }

    if m >= 24 {
        let kernel = catalog.hot_or_find_esimd(
            Some(HotKernel::FusedGateUpSiluPrefillSlm),
            KernelUnit::W4a16Gemv,
            || "launch_fused_gate_up_silu_prefill_slmERN".to_owned(),
        )?;
        let num_m_wgs = (m + 63) / 64;
        let num_n_wgs = (num_tiles + 3) / 4;
        let total_wgs = (num_m_wgs * num_n_wgs) as u32;
        let args = LaunchArgs::new()
            .scalar_i32(num_n_wgs)
            .scalar_i32(num_m_wgs)
            .scalar_i32(num_tiles)
            .scalar_i32(m)
            .scalar_i32(num_kg)
            .device_addr(sc_interleaved)
            .device_addr(qw_interleaved)
            .device_addr(x)
            .scalar_i32(hidden)
            .device_addr(out_mid)
            .scalar_i32(inter);
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::d1(total_wgs),
            &args,
            None,
            &[],
        );
    }

    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::FusedGateUpSiluDpas),
        KernelUnit::W4a16Gemv,
        || "launch_fused_gate_up_silu_dpasERN".to_owned(),
    )?;
    let m_blocks = ((m + 7) / 8) as u32;
    let global_n_wgs = ((num_tiles + 15) / 16) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(num_tiles)
        .scalar_i32(m)
        .scalar_i32(num_kg)
        .device_addr(qw_interleaved)
        .device_addr(x)
        .scalar_i32(hidden)
        .device_addr(sc_interleaved)
        .device_addr(out_mid)
        .scalar_i32(inter);
    sink.launch_kernel(
        kernel,
        GroupSize::new(16, 1, 1),
        GroupCount::new(global_n_wgs, m_blocks, 1),
        &args,
        None,
        &[],
    )
}

/// Chunked WY-form Gated DeltaNet prefill (`m > 8`, `head_dim == 128`).
pub fn gdn_chunked_prefill<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qkv_conv: u64,
    z: Option<u64>,
    a: u64,
    b: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    rec_state: u64,
    out: u64,
    m: i32,
    num_k_heads: i32,
    num_v_heads: i32,
    eps: f32,
    q_scale: f32,
    gate_type: AttnGateType,
) -> L0Result<()> {
    if m <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "gdn_chunked_prefill invalid dims: m={m}, nk={num_k_heads}, nv={num_v_heads}"
        )));
    }
    let has_gate = z.is_some() && gate_type != AttnGateType::None;
    let gate_code = if has_gate { gate_type as u32 } else { 0 };
    let gate_idx = gate_code as usize;
    let stage_a = catalog.hot_or_find(
        (gate_idx < 3).then_some(HotKernel::GdnChunkedPrefillStageA { gate_idx }),
        KernelUnit::GatedDeltanet,
        |k| {
            let sym_pat = format!(
                "launch_gdn_chunked_prefill_implILNS_12AttnGateTypeE{gate_code}ELb{}EE",
                usize::from(has_gate)
            );
            k.execution_env().simd_size == 1
                && k.name().contains(&sym_pat)
                && k.name().contains("nd_itemILi2E")
        },
    )?;
    let stage_b = catalog.hot_or_find(
        (gate_idx < 3).then_some(HotKernel::GdnChunkedPrefillStageB { gate_idx }),
        KernelUnit::GatedDeltanet,
        |k| {
            let sym_pat = format!(
                "launch_gdn_chunked_prefill_implILNS_12AttnGateTypeE{gate_code}ELb{}EE",
                usize::from(has_gate)
            );
            k.execution_env().simd_size == 1
                && k.name().contains(&sym_pat)
                && k.name().contains("nd_itemILi1E")
        },
    )?;

    let kv_ratio = num_v_heads / num_k_heads;
    let q_dim = (num_k_heads as u64) * 128;
    let v_dim = (num_v_heads as u64) * 128;
    let qkv_stride = 2 * q_dim + v_dim;

    let args_a = LaunchArgs::new()
        .scalar_i32(kv_ratio)
        .device_addr(a_log)
        .device_addr(dt_bias)
        .device_addr(rec_state)
        .scalar_i32(m)
        .device_addr(qkv_conv)
        .scalar_u64(qkv_stride)
        .scalar_u64(q_dim)
        .scalar_f32(eps)
        .device_addr(a)
        .scalar_i32(num_v_heads)
        .device_addr(b)
        .scalar_f32(q_scale)
        .device_addr(out)
        .scalar_u64(v_dim);
    sink.launch_kernel(
        stage_a,
        GroupSize::new(32, 1, 1),
        GroupCount::new(1, (num_v_heads * 2) as u32, 1),
        &args_a,
        None,
        &[],
    )?;

    let total_heads = (m as u64) * (num_v_heads as u64);
    let global_h_wgs = total_heads.div_ceil(16) as u32;
    let mut args_b = LaunchArgs::new()
        .scalar_u64(total_heads)
        .device_addr(out)
        .scalar_f32(eps)
        .device_addr(norm_w);
    if has_gate {
        args_b = args_b.device_addr(z.unwrap_or(0));
    }
    sink.launch_kernel(
        stage_b,
        GroupSize::d1(16),
        GroupCount::d1(global_h_wgs),
        &args_b,
        None,
        &[],
    )
}

/// Dispatches `head_dim == 256` XMX causal GQA FlashAttention prefill (`m > 8`).
pub fn gqa_prefill_256<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    q_rot: u64,
    attn_gate: Option<u64>,
    k_pages: u64,
    k_scales: u64,
    v_pages: u64,
    v_scales: u64,
    page_table: u64,
    attn_out: u64,
    m: i32,
    pos_start: i32,
    n_heads: i32,
    n_kv_heads: i32,
    gate_type: AttnGateType,
) -> L0Result<()> {
    if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "gqa_prefill_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        )));
    }
    let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
    let gate_code = if has_gate { gate_type as u32 } else { 0 };
    let gate_idx = gate_code as usize;
    let kernel = catalog.hot_or_find_esimd(
        (gate_idx < 3).then_some(HotKernel::Gqa256Prefill { gate_idx }),
        KernelUnit::GqaRope,
        || {
            format!(
                "launch_qwen38_gqa_prefill_256_implILNS_12AttnGateTypeE{gate_code}ELb{}EE",
                usize::from(has_gate)
            )
        },
    )?;
    let gqa_ratio = n_heads / n_kv_heads;
    let q_dim = n_heads * 256;
    let q_wg_tiles = (m + 31) / 32;
    let num_wgs = (n_heads * q_wg_tiles) as u32;

    let mut args = LaunchArgs::new()
        .scalar_i32(q_wg_tiles)
        .scalar_i32(gqa_ratio)
        .scalar_i32(m)
        .scalar_i32(pos_start)
        .device_addr(q_rot)
        .scalar_i32(q_dim)
        .device_addr(page_table)
        .scalar_i32(n_kv_heads)
        .device_addr(k_scales)
        .device_addr(k_pages)
        .device_addr(v_pages)
        .device_addr(v_scales);
    if has_gate {
        args = args.device_addr(attn_gate.unwrap_or(0));
    }
    args = args.device_addr(attn_out);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}

/// Dispatches fused GDN `a` and `b` FP16 projections across `[M, hidden] -> [M, num_v_heads]`.
pub fn gdn_ab_proj_f16<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    wa: u64,
    wb: u64,
    out_a: u64,
    out_b: u64,
    num_v_heads: i32,
    hidden: i32,
    m: i32,
) -> L0Result<()> {
    if num_v_heads <= 0 || hidden <= 0 || (hidden % 32) != 0 || m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "gdn_ab_proj_f16 invalid dims: nv={num_v_heads}, hidden={hidden}, m={m}"
        )));
    }
    let k_local = if (hidden % 1280) == 0 { 40 } else { 16 };
    let num_c32 = hidden / 32;
    let mut off = 0i32;
    while off < m {
        let cm = (m - off).min(8);
        let hot = Some(HotKernel::GdnAbProjF16 {
            cm_idx: (cm - 1) as usize,
            k40: k_local == 40,
        });
        let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::HcQsaPle, || {
            format!("launch_gdn_ab_proj_f16_implILi{cm}ELi{k_local}EE")
        })?;
        let x_ptr = x + (off as u64) * (hidden as u64) * 2;
        let a_ptr = out_a + (off as u64) * (num_v_heads as u64) * 2;
        let b_ptr = out_b + (off as u64) * (num_v_heads as u64) * 2;

        let mut args = LaunchArgs::new()
            .scalar_i32(hidden)
            .device_addr(wa)
            .device_addr(wb);
        if k_local == 40 {
            args = args.scalar_i32(num_c32);
        }
        args = args.device_addr(x_ptr);
        if cm > 1 {
            args = args.scalar_i32(num_v_heads);
        }
        args = args.device_addr(a_ptr).device_addr(b_ptr);

        sink.launch_kernel(
            kernel,
            GroupSize::new(k_local as u32, 1, 1),
            GroupCount::new(1, num_v_heads as u32, 1),
            &args,
            None,
            &[],
        )?;
        off += cm;
    }
    Ok(())
}

pub(crate) fn push_u64_schema(
    args: LaunchArgs,
    schemas: &[ZeArgSchema],
    idx: usize,
    val: u64,
) -> LaunchArgs {
    match schemas.get(idx).map(|s| s.kind) {
        Some(ZeArgKind::DevicePtr { .. }) => args.device_addr(val),
        _ => args.scalar_u64(val),
    }
}

/// Batched active-expert `W4A16_G128` Gate+Up+SwiGLU for decode (`M=1`, pairs with [`xedeek_l0::MoeKernels::moe_w4a16_down_accum`]).
pub fn moe_w4a16_gate_up_swiglu<S: ComputeSink + ?Sized>(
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
    split_k: i32,
) -> L0Result<()> {
    if num_active <= 0 || inter <= 0 || (inter % 16) != 0 || hidden <= 0 || (hidden % 128) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "moe_w4a16_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
        )));
    }
    let num_kg = hidden / 128;
    let mut sk = if split_k <= 0 {
        if (num_kg % 8) == 0 {
            8
        } else if (num_kg % 4) == 0 {
            4
        } else {
            1
        }
    } else {
        split_k.min(8)
    };
    while sk > 1 && num_kg < sk {
        sk /= 2;
    }
    let softcap = gate_cap > 0.0 || up_cap > 0.0;
    let hot = HotKernel::moe_gu_sk_idx(sk)
        .map(|sk_idx| HotKernel::MoeW4a16GateUpSwiglu { sk_idx, softcap });
    let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
        format!(
            "launch_moe_gate_up_swiglu_implILi{sk}ELb{}EE",
            usize::from(softcap)
        )
    })?;
    let schemas = kernel.arg_schemas();

    let wg_tiles = if sk <= 2 { 32 / sk } else { 16 / sk };
    let local = (wg_tiles * sk) as u32;
    let num_tiles = inter / 16;
    let total_tiles = num_active * num_tiles;
    let num_wgs = ((total_tiles + wg_tiles - 1) / wg_tiles) as u32;
    let expert_qw_stride = ((2 * inter) as u64 / 16) * (num_kg as u64) * 256;
    let expert_sc_stride = ((2 * inter) as u64) * (num_kg as u64);

    let mut args = LaunchArgs::new()
        .scalar_i32(num_tiles)
        .scalar_i32(total_tiles)
        .device_addr(active_expert_ids)
        .scalar_i32(num_kg)
        .device_addr(experts_qw);
    args = push_u64_schema(args, schemas, 5, expert_qw_stride);
    args = args.device_addr(experts_sc);
    args = push_u64_schema(args, schemas, 7, expert_sc_stride);
    args = args.device_addr(x);
    if softcap {
        args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
    }
    args = args.device_addr(out_mid).scalar_i32(inter);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(local),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}

/// Grouped multi-token MoE Gate+Up+SwiGLU for verify/prefill (`W3A16_G64` or `W4A16_G128`).
pub fn moe_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    is_w3a16: bool,
    x: u64,
    experts_qw: u64,
    experts_sc: u64,
    group_slots: u64,
    group_tok_cnt: u64,
    group_tok_ids: u64,
    group_pair_ids: u64,
    out_mid: u64,
    num_groups: i32,
    inter: i32,
    hidden: i32,
    gate_cap: f32,
    up_cap: f32,
) -> L0Result<()> {
    if num_groups <= 0 {
        return Ok(());
    }
    let group_size = if is_w3a16 { 64 } else { 128 };
    if inter <= 0 || (inter % 16) != 0 || hidden <= 0 || (hidden % group_size) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "moe_gate_up_swiglu_grouped invalid dims: inter={inter}, hidden={hidden}"
        )));
    }
    let unit = if is_w3a16 {
        KernelUnit::MoeW3a16
    } else {
        KernelUnit::MoeW4a16
    };
    let softcap = gate_cap > 0.0 || up_cap > 0.0;
    let sc_tag = if softcap { "Lb1" } else { "Lb0" };
    let num_kg = hidden / group_size;
    let num_tiles = inter / 16;
    let expert_qw_stride = if is_w3a16 {
        ((2 * inter) as u64 / 16) * (num_kg as u64) * 96
    } else {
        ((2 * inter) as u64 / 16) * (num_kg as u64) * 256
    };
    let expert_sc_stride = ((2 * inter) as u64) * (num_kg as u64);

    if num_groups > 128 {
        let hot = if is_w3a16 {
            HotKernel::MoeW3a16GateUpSwigluXmx { softcap }
        } else {
            HotKernel::MoeW4a16GateUpSwigluXmx { softcap }
        };
        let kernel = catalog.hot_or_find_esimd(Some(hot), unit, || {
            if is_w3a16 {
                format!("launch_moe_w3a16_gate_up_swiglu_xmx_implI{sc_tag}EE")
            } else {
                format!("launch_moe_w4a16_gate_up_swiglu_xmx_implI{sc_tag}EE")
            }
        })?;
        let schemas = kernel.arg_schemas();
        let group_stride = 8i32;
        let k_merge = 8i32;
        let wgs_per_bundle = (num_tiles + 3) / 4;
        let num_wgs = (num_groups * wgs_per_bundle) as u32;

        let mut args = LaunchArgs::new()
            .scalar_i32(wgs_per_bundle)
            .scalar_i32(1) // m_chunks
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .scalar_i32(k_merge)
            .scalar_i32(num_groups)
            .device_addr(x)
            .device_addr(experts_qw);
        args = push_u64_schema(args, schemas, 8, expert_qw_stride);
        args = args.device_addr(experts_sc);
        args = push_u64_schema(args, schemas, 10, expert_sc_stride);
        args = args
            .device_addr(group_tok_ids)
            .device_addr(group_pair_ids)
            .device_addr(out_mid)
            .scalar_i32(group_stride)
            .scalar_i32(num_tiles)
            .scalar_i32(num_kg)
            .scalar_i32(inter)
            .scalar_i32(hidden);
        if softcap {
            args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
        }
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::d1(num_wgs),
            &args,
            None,
            &[],
        );
    }

    let sk = if (num_kg % 8) == 0 {
        8
    } else if (num_kg % 4) == 0 {
        4
    } else {
        1
    };
    let hot = HotKernel::moe_gu_sk_idx(sk).map(|sk_idx| {
        if is_w3a16 {
            HotKernel::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap }
        } else {
            HotKernel::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap }
        }
    });
    let kernel = catalog.hot_or_find_esimd(hot, unit, || {
        if is_w3a16 {
            format!("launch_moe_w3a16_gate_up_swiglu_grouped_implILi{sk}E{sc_tag}EE")
        } else {
            format!("launch_moe_gate_up_swiglu_grouped_implILi{sk}E{sc_tag}EE")
        }
    })?;
    let schemas = kernel.arg_schemas();
    let wg_tiles = if sk == 1 { 16 } else { 16 / sk };
    let wgs_per_group = (num_tiles + wg_tiles - 1) / wg_tiles;
    let num_wgs = (num_groups * wgs_per_group) as u32;

    let mut args = LaunchArgs::new()
        .scalar_i32(wgs_per_group)
        .device_addr(group_slots)
        .device_addr(group_tok_cnt);
    if schemas.len() == 16 + 2 * usize::from(softcap) {
        // W4A16 SPLIT_K >= 4 (16 or 18 args) captures `num_groups` before `x`;
        // W3A16 and SPLIT_K == 1 (15 or 17 args) omit `num_groups`.
        args = args
            .scalar_i32(num_groups)
            .device_addr(x)
            .device_addr(experts_qw);
        args = push_u64_schema(args, schemas, 6, expert_qw_stride);
        args = args.device_addr(experts_sc);
        args = push_u64_schema(args, schemas, 8, expert_sc_stride);
        args = args
            .device_addr(group_tok_ids)
            .device_addr(group_pair_ids)
            .device_addr(out_mid)
            .scalar_i32(num_tiles)
            .scalar_i32(num_kg)
            .scalar_i32(inter)
            .scalar_i32(hidden);
        if softcap {
            args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
        }
    } else if !is_w3a16 {
        // W4A16 SPLIT_K == 1 omits `num_groups` and defines `store_swiglu` before the `x` loop,
        // capturing `[gate_cap, up_cap,] out_mid, inter` before `x, hidden`.
        args = args.scalar_i32(num_tiles).device_addr(experts_qw);
        args = push_u64_schema(args, schemas, 5, expert_qw_stride);
        args = args.device_addr(experts_sc);
        args = push_u64_schema(args, schemas, 7, expert_sc_stride);
        args = args
            .scalar_i32(num_kg)
            .device_addr(group_tok_ids)
            .device_addr(group_pair_ids);
        if softcap {
            args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
        }
        args = args
            .device_addr(out_mid)
            .scalar_i32(inter)
            .device_addr(x)
            .scalar_i32(hidden);
    } else {
        // W3A16 grouped omits `num_groups` and defines `store_swiglu` after the `x` loop.
        args = args.scalar_i32(num_tiles).device_addr(experts_qw);
        args = push_u64_schema(args, schemas, 5, expert_qw_stride);
        args = args.device_addr(experts_sc);
        args = push_u64_schema(args, schemas, 7, expert_sc_stride);
        args = args
            .scalar_i32(num_kg)
            .device_addr(group_tok_ids)
            .device_addr(group_pair_ids)
            .device_addr(x)
            .scalar_i32(hidden)
            .device_addr(out_mid)
            .scalar_i32(inter);
        if softcap {
            args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
        }
    }
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}

fn moe_down_grouped_stage1<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    is_w3a16: bool,
    x_mid: u64,
    experts_qw: u64,
    experts_sc: u64,
    group_slots: u64,
    group_tok_cnt: u64,
    group_pair_ids: u64,
    group_tok_wts: u64,
    pair_out_scratch: u64,
    m: i32,
    num_groups: i32,
    hidden: i32,
    inter: i32,
) -> L0Result<()> {
    if num_groups <= 0 {
        return Ok(());
    }
    let group_size = if is_w3a16 { 64 } else { 128 };
    let unit = if is_w3a16 {
        KernelUnit::MoeW3a16
    } else {
        KernelUnit::MoeW4a16
    };
    let num_n_tiles = hidden / 16;
    let num_kg = inter / group_size;
    let expert_qw_stride = if is_w3a16 {
        (num_n_tiles as u64) * (num_kg as u64) * 96
    } else {
        (num_n_tiles as u64) * (num_kg as u64) * 256
    };
    let expert_sc_stride = (hidden as u64) * (num_kg as u64);

    if m > 8 {
        let hot = if is_w3a16 {
            HotKernel::MoeW3a16DownGroupedXmxStage1
        } else {
            HotKernel::MoeW4a16DownGroupedXmxStage1
        };
        let kernel = catalog.hot_or_find_esimd(Some(hot), unit, || {
            if is_w3a16 {
                "launch_moe_w3a16_down_grouped_xmx_stage1ERN".to_owned()
            } else {
                "launch_moe_w4a16_down_grouped_xmx_stage1ERN".to_owned()
            }
        })?;
        let schemas = kernel.arg_schemas();
        let wgs_per_bundle = (num_n_tiles + 15) / 16;
        let num_wgs = (num_groups * wgs_per_bundle) as u32;
        let mut args = LaunchArgs::new()
            .scalar_i32(wgs_per_bundle)
            .scalar_i32(1) // m_chunks
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .scalar_i32(4) // k_merge
            .scalar_i32(num_groups)
            .scalar_i32(num_n_tiles)
            .device_addr(group_pair_ids)
            .scalar_i32(8) // group_stride
            .scalar_i32(inter)
            .device_addr(experts_qw);
        args = push_u64_schema(args, schemas, 11, expert_qw_stride);
        args = args.device_addr(experts_sc);
        args = push_u64_schema(args, schemas, 13, expert_sc_stride);
        args = args
            .scalar_i32(num_kg)
            .device_addr(x_mid)
            .device_addr(group_tok_wts)
            .device_addr(pair_out_scratch)
            .scalar_i32(hidden);
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::d1(num_wgs),
            &args,
            None,
            &[],
        );
    }

    let sk = if (num_kg % 4) == 0 && num_kg >= 8 {
        4
    } else if !is_w3a16 && (num_kg % 5) == 0 {
        5
    } else if num_kg >= 4 {
        2
    } else {
        1
    };
    let hot = if is_w3a16 {
        HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeW3a16DownGroupedStage1 { sk_idx })
    } else {
        HotKernel::moe_dn_grp_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW4a16DownGroupedStage1 { sk_idx })
    };
    let kernel = catalog.hot_or_find_esimd(hot, unit, || {
        if is_w3a16 {
            format!("launch_moe_w3a16_down_grouped_stage1ILi{sk}EE")
        } else {
            format!("launch_moe_w4a16_down_grouped_stage1ILi{sk}EE")
        }
    })?;
    let schemas = kernel.arg_schemas();
    let wg_tiles = if sk == 5 { 4 } else { 16 / sk };
    let local = (wg_tiles * sk) as u32;
    let wgs_per_group = (num_n_tiles + wg_tiles - 1) / wg_tiles;
    let num_wgs = (num_groups * wgs_per_group) as u32;
    let mut args = LaunchArgs::new()
        .scalar_i32(wgs_per_group)
        .device_addr(group_slots)
        .device_addr(group_tok_cnt)
        .scalar_i32(num_n_tiles)
        .device_addr(experts_qw);
    args = push_u64_schema(args, schemas, 5, expert_qw_stride);
    args = args.device_addr(experts_sc);
    args = push_u64_schema(args, schemas, 7, expert_sc_stride);
    args = args
        .scalar_i32(num_kg)
        .device_addr(group_pair_ids)
        .device_addr(group_tok_wts)
        .device_addr(x_mid)
        .scalar_i32(inter)
        .device_addr(pair_out_scratch)
        .scalar_i32(hidden);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(local),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}

/// Grouped multi-token MoE Down-projection + deterministic token reduction (`W3A16_G64` or `W4A16_G128`).
pub fn moe_down_grouped_accum<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    is_w3a16: bool,
    x_mid: u64,
    experts_qw: u64,
    experts_sc: u64,
    group_slots: u64,
    group_tok_cnt: u64,
    group_pair_ids: u64,
    group_tok_wts: u64,
    tok_hot_cnt: u64,
    tok_hot_pair_ids: u64,
    pair_out_scratch: u64,
    y: u64,
    m: i32,
    top_k: i32,
    num_groups: i32,
    hidden: i32,
    inter: i32,
    residual_add: Option<u64>,
) -> L0Result<()> {
    let group_size = if is_w3a16 { 64 } else { 128 };
    if m <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % group_size) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "moe_down_grouped_accum invalid dims: m={m}, hidden={hidden}, inter={inter}"
        )));
    }
    let unit = if is_w3a16 {
        KernelUnit::MoeW3a16
    } else {
        KernelUnit::MoeW4a16
    };
    moe_down_grouped_stage1(
        catalog,
        sink,
        is_w3a16,
        x_mid,
        experts_qw,
        experts_sc,
        group_slots,
        group_tok_cnt,
        group_pair_ids,
        group_tok_wts,
        pair_out_scratch,
        m,
        num_groups,
        hidden,
        inter,
    )?;

    let use_vec64 = (hidden % 64) == 0;
    let hot = if is_w3a16 {
        HotKernel::MoeW3a16DownReduceStage2 { vec64: use_vec64 }
    } else {
        HotKernel::MoeW4a16DownReduceStage2 { vec64: use_vec64 }
    };
    let red_k = catalog.hot_or_find(Some(hot), unit, |k| {
        let red_pat = if is_w3a16 {
            "launch_moe_w3a16_down_reduce_stage2ERN"
        } else {
            "launch_moe_w4a16_down_reduce_stage2ERN"
        };
        k.execution_env().simd_size == 1
            && k.name().contains(red_pat)
            && if use_vec64 {
                !k.name().ends_with("0_")
            } else {
                k.name().ends_with("0_")
            }
    })?;
    let (vec_w, local_w) = if use_vec64 { (64, 8) } else { (16, 16) };
    let num_vec_tiles = hidden / vec_w;
    let red_wgs = ((num_vec_tiles + local_w - 1) / local_w) as u32;
    let args2 = LaunchArgs::new()
        .scalar_i32(num_vec_tiles)
        .device_addr(tok_hot_cnt)
        .device_addr(tok_hot_pair_ids)
        .scalar_i32(top_k)
        .device_addr(pair_out_scratch)
        .scalar_i32(hidden)
        .device_addr(residual_add.unwrap_or(0))
        .device_addr(y);
    sink.launch_kernel(
        red_k,
        GroupSize::new(local_w as u32, 1, 1),
        GroupCount::new(red_wgs, m as u32, 1),
        &args2,
        None,
        &[],
    )
}

/// Grouped multi-token `W4A16_G128` MoE Down-projection + fused 4-stream HC post-injection,
/// with optional folded `W4A16_G128` `shared_dn` GEMV for `M = 1..4`.
pub fn moe_w4a16_down_grouped_accum_hc_inject<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_mid: u64,
    experts_qw: u64,
    experts_sc: u64,
    group_slots: u64,
    group_tok_cnt: u64,
    group_tok_ids: u64,
    group_pair_ids: u64,
    group_tok_wts: u64,
    tok_hot_cnt: u64,
    tok_hot_pair_ids: u64,
    pair_out_scratch: u64,
    x_hc: u64,
    mlp_post: u64,
    mlp_post_stride: i32,
    shared_out: Option<u64>,
    sh_post: Option<u64>,
    sh_post_stride: i32,
    shared_dn: Option<(u64, u64, u64)>,
    m: i32,
    top_k: i32,
    num_groups: i32,
    hidden: i32,
    inter: i32,
) -> L0Result<()> {
    if m <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % 128) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "moe_w4a16_down_grouped_accum_hc_inject invalid dims: m={m}, hidden={hidden}, inter={inter}"
        )));
    }
    if (2..=4).contains(&m) {
        return xedeek_l0::MoeKernels::new(catalog).moe_w4a16_down_mb_hc_inject(
            sink,
            x_mid,
            experts_qw,
            experts_sc,
            group_slots,
            group_tok_cnt,
            group_tok_ids,
            group_pair_ids,
            group_tok_wts,
            x_hc,
            mlp_post,
            mlp_post_stride,
            shared_out,
            sh_post,
            sh_post_stride,
            shared_dn,
            m,
            num_groups,
            hidden,
            inter,
            0,
            None,
            &[],
        );
    }
    moe_down_grouped_stage1(
        catalog,
        sink,
        false,
        x_mid,
        experts_qw,
        experts_sc,
        group_slots,
        group_tok_cnt,
        group_pair_ids,
        group_tok_wts,
        pair_out_scratch,
        m,
        num_groups,
        hidden,
        inter,
    )?;
    if let (Some((sh_mid, sh_qw, sh_sc)), Some(sp)) = (shared_dn, sh_post) {
        return xedeek_l0::MoeKernels::new(catalog)
            .moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
                sink,
                pair_out_scratch,
                tok_hot_cnt,
                tok_hot_pair_ids,
                sh_mid,
                sh_qw,
                sh_sc,
                x_hc,
                mlp_post,
                mlp_post_stride,
                sp,
                sh_post_stride,
                m,
                top_k,
                hidden,
                inter,
                0,
                None,
                &[],
            );
    }
    xedeek_l0::MoeKernels::new(catalog).moe_w4a16_down_reduce_stage2_hc_inject(
        sink,
        pair_out_scratch,
        tok_hot_cnt,
        tok_hot_pair_ids,
        x_hc,
        mlp_post,
        mlp_post_stride,
        shared_out,
        sh_post,
        sh_post_stride,
        m,
        top_k,
        hidden,
        None,
        &[],
    )
}

/// Finds an ESIMD kernel (`simd_size == 1`) in `unit` matching all `substrings`.
pub(crate) fn find_esimd_kernel<'a>(
    catalog: &'a KernelCatalog,
    unit: KernelUnit,
    substrings: &[&str],
) -> L0Result<&'a Kernel> {
    catalog.find_kernel(unit, |k| {
        k.execution_env().simd_size == 1 && substrings.iter().all(|s| k.name().contains(s))
    })
}

/// Optional shared-expert `W4A16_G128` Gate+Up+SiLU arguments for heterogeneous-WG
/// fusion with MoE Router Stage 1 (`m in {1..4}`, `hidden % 128 == 0`, `sh_inter % 16 == 0`).
#[derive(Clone, Copy, Debug)]
pub struct SharedGuFusedArgs {
    /// Device address of interleaved `W4A16_G128` gate+up packed weights.
    pub qw: u64,
    /// Device address of interleaved `W4A16_G128` gate+up scales.
    pub sc: u64,
    /// Device address of output `[m, sh_inter]` FP16 activation buffer.
    pub out_mid: u64,
    /// Shared-expert intermediate dimension (`sh_inter % 16 == 0`).
    pub sh_inter: i32,
}

/// Heterogeneous-WG fused MoE Router Stage-1 GEMV + Shared-Expert `W4A16_G128` Gate+Up+SiLU (`m in {1..4}`).
pub fn moe_router_stage1_with_shared_gu<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    num_experts: i32,
    hidden: i32,
    shared_gu: SharedGuFusedArgs,
    m: i32,
) -> L0Result<()> {
    if num_experts <= 0
        || num_experts > 512
        || hidden <= 0
        || (hidden % 128) != 0
        || shared_gu.sh_inter <= 0
        || (shared_gu.sh_inter % 16) != 0
        || !(1..=4).contains(&m)
    {
        return Err(L0Error::InvalidArgument(format!(
            "moe_router_stage1_with_shared_gu invalid params: E={num_experts}, hidden={hidden}, sh_inter={}, m={m}",
            shared_gu.sh_inter
        )));
    }
    let m_idx = (m - 1) as usize;
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx }),
        KernelUnit::HcQsaPle,
        || format!("launch_moe_router_stage1_with_shared_gu_implILi{m}EE"),
    )?;
    let router_wgs = (num_experts + 3) / 4;
    let num_c32 = hidden / 32;
    let num_k_groups = hidden / 128;
    let num_sh_tiles = shared_gu.sh_inter / 16;
    let total_wgs = (router_wgs + num_sh_tiles) as u32;
    let mut args = LaunchArgs::new()
        .scalar_i32(router_wgs)
        .scalar_i32(num_c32)
        .scalar_i32(num_experts)
        .scalar_i32(hidden)
        .device_addr(router_w)
        .device_addr(x)
        .device_addr(logits_scratch)
        .device_addr(router_bias.unwrap_or(0))
        .scalar_i32(num_k_groups)
        .scalar_i32(num_sh_tiles)
        .device_addr(shared_gu.qw)
        .device_addr(shared_gu.sc)
        .device_addr(shared_gu.out_mid);
    if m >= 2 {
        args = args.scalar_i32(shared_gu.sh_inter);
    }
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(total_wgs),
        &args,
        None,
        &[],
    )
}

/// Dispatches 512E MoE router GEMV + exact Top-K + optional shared gate for `1 <= m <= 8`.
pub fn moe_router_512_topk<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    out_ids: u64,
    out_wts: u64,
    out_k_eff: Option<u64>,
    num_experts: i32,
    hidden: i32,
    top_k: i32,
    use_sigmoid: bool,
    norm_topk_prob: bool,
    route_scale: f32,
    moe_top_p: f32,
    moe_min_k: i32,
    shared_gate_w: Option<u64>,
    mlp_hc_post: Option<u64>,
    out_shared_hc_post: Option<u64>,
    m: i32,
    broadcast_mlp_post: bool,
) -> L0Result<()> {
    moe_router_512_topk_with_hot_pack(
        catalog,
        sink,
        x,
        router_w,
        router_bias,
        logits_scratch,
        out_ids,
        out_wts,
        out_k_eff,
        num_experts,
        hidden,
        top_k,
        use_sigmoid,
        norm_topk_prob,
        route_scale,
        moe_top_p,
        moe_min_k,
        shared_gate_w,
        mlp_hc_post,
        out_shared_hc_post,
        m,
        broadcast_mlp_post,
        None,
        None,
        None,
        None,
    )
}

/// 2-stage MoE router GEMV + Top-K + optional fused `hot_pack` slot mapping (eliminates `moe_build_hot_pack_dev` launch).
pub fn moe_router_512_topk_with_hot_pack<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    out_ids: u64,
    out_wts: u64,
    out_k_eff: Option<u64>,
    num_experts: i32,
    hidden: i32,
    top_k: i32,
    use_sigmoid: bool,
    norm_topk_prob: bool,
    route_scale: f32,
    moe_top_p: f32,
    moe_min_k: i32,
    shared_gate_w: Option<u64>,
    mlp_hc_post: Option<u64>,
    out_shared_hc_post: Option<u64>,
    m: i32,
    broadcast_mlp_post: bool,
    slot_table_layer: Option<u64>,
    out_hot_slots: Option<u64>,
    out_hot_wts: Option<u64>,
    shared_gu: Option<SharedGuFusedArgs>,
) -> L0Result<()> {
    if num_experts <= 0
        || num_experts > 512
        || top_k <= 0
        || top_k > 16
        || top_k > num_experts
        || hidden <= 0
        || (hidden % 32) != 0
        || m <= 0
        || m > 8
    {
        return Err(L0Error::InvalidArgument(format!(
            "moe_router_512_topk invalid params: E={num_experts}, top_k={top_k}, hidden={hidden}, m={m}"
        )));
    }
    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    if m == 1 && num_experts <= 512 {
        let num_c32 = hidden / 32;
        if let Some(sh) =
            shared_gu.filter(|sh| (hidden % 128) == 0 && sh.sh_inter > 0 && (sh.sh_inter % 16) == 0)
        {
            let k_s1 = catalog.hot_or_find_esimd(
                Some(HotKernel::MoeRouterStage1SharedGuGateM1),
                KernelUnit::HcQsaPle,
                || "launch_moe_router_stage1_shared_gu_gate_m1ERN".to_owned(),
            )?;
            let router_wgs = (num_experts + 7) / 8;
            let num_k_groups = hidden / 128;
            let num_sh_tiles = sh.sh_inter / 16;
            let total_wgs = (router_wgs + num_sh_tiles) as u32;
            let args1 = LaunchArgs::new()
                .scalar_i32(router_wgs)
                .scalar_i32(num_c32)
                .scalar_i32(num_experts)
                .device_addr(router_w)
                .scalar_i32(hidden)
                .device_addr(x)
                .device_addr(logits_scratch)
                .device_addr(router_bias.unwrap_or(0))
                .scalar_i32(num_k_groups)
                .scalar_i32(num_sh_tiles)
                .device_addr(sh.qw)
                .device_addr(sh.sc)
                .device_addr(sh.out_mid);
            sink.launch_kernel(
                k_s1,
                GroupSize::d1(16),
                GroupCount::d1(total_wgs),
                &args1,
                None,
                &[],
            )?;
        } else if let Some(sh) = shared_gu {
            moe_router_stage1_with_shared_gu(
                catalog,
                sink,
                x,
                router_w,
                router_bias,
                logits_scratch,
                num_experts,
                hidden,
                sh,
                1,
            )?;
        } else {
            let stage1 = catalog.hot_or_find(
                Some(HotKernel::MoeRouter512TopkStage1 { m_idx: 0 }),
                KernelUnit::HcQsaPle,
                |k| {
                    k.execution_env().simd_size == 1
                        && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                        && k.name().ends_with("nd_itemILi1EEEE_")
                },
            )?;
            let n_stage1_wgs = ((num_experts + 7) / 8) as u32;
            let args1 = LaunchArgs::new()
                .scalar_i32(num_c32)
                .scalar_i32(num_experts)
                .scalar_i32(hidden)
                .device_addr(router_w)
                .device_addr(x)
                .device_addr(logits_scratch)
                .device_addr(router_bias.unwrap_or(0));
            sink.launch_kernel(
                stage1,
                GroupSize::d1(32),
                GroupCount::d1(n_stage1_wgs),
                &args1,
                None,
                &[],
            )?;
        }

        let k_s2 = if num_experts <= 256 {
            catalog.hot_or_find_esimd(
                Some(HotKernel::MoeRouterStage2Fast256M1),
                KernelUnit::HcQsaPle,
                || "launch_moe_router_stage2_fast_256_m1ERN".to_owned(),
            )?
        } else {
            catalog.hot_or_find_esimd(
                Some(HotKernel::MoeRouterStage2Fast512M1),
                KernelUnit::HcQsaPle,
                || "launch_moe_router_stage2_fast_512_m1ERN".to_owned(),
            )?
        };
        let n_s2_wgs = 1 + u32::from(do_shared);
        let args2 = LaunchArgs::new()
            .device_addr(shared_gate_w.unwrap_or(0))
            .device_addr(out_shared_hc_post.unwrap_or(0))
            .device_addr(mlp_hc_post.unwrap_or(0))
            .scalar_i32(num_c32)
            .device_addr(x)
            .scalar_i32(num_experts)
            .device_addr(logits_scratch)
            .scalar_bool(use_sigmoid)
            .scalar_i32(top_k)
            .scalar_f32(moe_top_p)
            .scalar_i32(moe_min_k)
            .scalar_bool(norm_topk_prob)
            .scalar_f32(route_scale)
            .device_addr(out_ids)
            .device_addr(out_wts)
            .device_addr(out_k_eff.unwrap_or(0))
            .device_addr(slot_table_layer.unwrap_or(0))
            .device_addr(out_hot_slots.unwrap_or(0))
            .device_addr(out_hot_wts.unwrap_or(0));
        return sink.launch_kernel(
            k_s2,
            GroupSize::d1(16),
            GroupCount::d1(n_s2_wgs),
            &args2,
            None,
            &[],
        );
    }

    let m_idx = (m - 1) as usize;
    let stage2 = catalog.hot_or_find(
        Some(HotKernel::MoeRouter512TopkStage2 { m_idx }),
        KernelUnit::HcQsaPle,
        |k| {
            let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
            k.execution_env().simd_size == 1
                && k.name().contains(&pat)
                && k.name().ends_with("nd_itemILi1EEEE0_")
        },
    )?;

    let num_c32 = hidden / 32;
    if let Some(sh) = shared_gu {
        moe_router_stage1_with_shared_gu(
            catalog,
            sink,
            x,
            router_w,
            router_bias,
            logits_scratch,
            num_experts,
            hidden,
            sh,
            m,
        )?;
    } else {
        let stage1 = catalog.hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage1 { m_idx }),
            KernelUnit::HcQsaPle,
            |k| {
                let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
                k.execution_env().simd_size == 1
                    && k.name().contains(&pat)
                    && k.name().ends_with("nd_itemILi1EEEE_")
            },
        )?;
        let n_stage1_wgs = ((num_experts + 7) / 8) as u32;
        let args1 = LaunchArgs::new()
            .scalar_i32(num_c32)
            .scalar_i32(num_experts)
            .scalar_i32(hidden)
            .device_addr(router_w)
            .device_addr(x)
            .device_addr(logits_scratch)
            .device_addr(router_bias.unwrap_or(0));
        sink.launch_kernel(
            stage1,
            GroupSize::d1(32),
            GroupCount::d1(n_stage1_wgs),
            &args1,
            None,
            &[],
        )?;
    }

    let n_stage2_wgs = (m + i32::from(do_shared)) as u32;
    let args2 = LaunchArgs::new()
        .device_addr(shared_gate_w.unwrap_or(0))
        .scalar_bool(broadcast_mlp_post)
        .device_addr(mlp_hc_post.unwrap_or(0))
        .device_addr(out_shared_hc_post.unwrap_or(0))
        .scalar_i32(num_c32)
        .scalar_i32(hidden)
        .device_addr(x)
        .device_addr(logits_scratch)
        .scalar_i32(num_experts)
        .device_addr(out_ids)
        .scalar_i32(top_k)
        .device_addr(out_wts)
        .scalar_bool(use_sigmoid)
        .scalar_f32(moe_top_p)
        .scalar_i32(moe_min_k)
        .scalar_bool(norm_topk_prob)
        .scalar_f32(route_scale)
        .device_addr(out_k_eff.unwrap_or(0))
        .device_addr(slot_table_layer.unwrap_or(0))
        .device_addr(out_hot_slots.unwrap_or(0))
        .device_addr(out_hot_wts.unwrap_or(0));
    sink.launch_kernel(
        stage2,
        GroupSize::d1(16),
        GroupCount::d1(n_stage2_wgs),
        &args2,
        None,
        &[],
    )
}

/// 2-stage `M=2` MoE router GEMV + fused Top-K + `DeviceHotBatchMeta` builder
/// (eliminates standalone `moe_build_batch_hot_meta_dev` launch on the `M=2` verify hot path).
fn moe_router_512_topk_m2_with_batch_meta<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    out_ids: u64,
    out_wts: u64,
    out_k_eff: Option<u64>,
    num_experts: i32,
    hidden: i32,
    top_k: i32,
    use_sigmoid: bool,
    norm_topk_prob: bool,
    route_scale: f32,
    moe_top_p: f32,
    moe_min_k: i32,
    shared_gate_w: Option<u64>,
    mlp_hc_post: Option<u64>,
    out_shared_hc_post: Option<u64>,
    broadcast_mlp_post: bool,
    slot_table_layer: u64,
    out_batch_meta: u64,
    shared_gu: Option<SharedGuFusedArgs>,
) -> L0Result<()> {
    if num_experts <= 0
        || num_experts > 512
        || top_k <= 0
        || top_k > 16
        || top_k > num_experts
        || hidden <= 0
        || (hidden % 32) != 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "moe_router_512_topk_m2_with_batch_meta invalid params: E={num_experts}, top_k={top_k}, hidden={hidden}"
        )));
    }
    let stage2 = catalog.hot_or_find_esimd(
        Some(HotKernel::MoeRouter512TopkM2Stage2Meta),
        KernelUnit::HcQsaPle,
        || "launch_moe_router_512_topk_m2_stage2_metaERN".to_owned(),
    )?;

    if let Some(sh) = shared_gu {
        moe_router_stage1_with_shared_gu(
            catalog,
            sink,
            x,
            router_w,
            router_bias,
            logits_scratch,
            num_experts,
            hidden,
            sh,
            2,
        )?;
    } else {
        let stage1 = catalog.hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage1 { m_idx: 1 }),
            KernelUnit::HcQsaPle,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_router_512_topk_implILi2EE")
                    && k.name().contains("EUlNS3_7nd_item")
            },
        )?;
        let num_c32 = hidden / 32;
        let n_stage1_wgs = ((num_experts + 7) / 8) as u32;
        let args1 = LaunchArgs::new()
            .scalar_i32(num_c32)
            .scalar_i32(num_experts)
            .scalar_i32(hidden)
            .device_addr(router_w)
            .device_addr(x)
            .device_addr(logits_scratch)
            .device_addr(router_bias.unwrap_or(0));
        sink.launch_kernel(
            stage1,
            GroupSize::d1(32),
            GroupCount::d1(n_stage1_wgs),
            &args1,
            None,
            &[],
        )?;
    }

    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    let n_stage2_wgs = if do_shared { 2u32 } else { 1u32 };
    let args2 = LaunchArgs::new()
        .device_addr(shared_gate_w.unwrap_or(0))
        .scalar_bool(broadcast_mlp_post)
        .device_addr(mlp_hc_post.unwrap_or(0))
        .device_addr(out_shared_hc_post.unwrap_or(0))
        .scalar_i32(hidden)
        .device_addr(x)
        .device_addr(logits_scratch)
        .scalar_i32(num_experts)
        .device_addr(out_ids)
        .scalar_i32(top_k)
        .device_addr(out_wts)
        .scalar_bool(use_sigmoid)
        .scalar_f32(moe_top_p)
        .scalar_i32(moe_min_k)
        .scalar_bool(norm_topk_prob)
        .scalar_f32(route_scale)
        .device_addr(out_k_eff.unwrap_or(0))
        .device_addr(slot_table_layer)
        .device_addr(out_batch_meta);
    sink.launch_kernel(
        stage2,
        GroupSize::d1(32),
        GroupCount::d1(n_stage2_wgs),
        &args2,
        None,
        &[],
    )
}

/// 2-stage `M=2..4` MoE router GEMV + fused Top-K + `DeviceHotBatchMeta` builder
/// (eliminates standalone `moe_build_batch_hot_meta_dev` launch on `M=2..4` verify paths).
pub fn moe_router_512_topk_mb_with_batch_meta<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    out_ids: u64,
    out_wts: u64,
    out_k_eff: Option<u64>,
    num_experts: i32,
    hidden: i32,
    top_k: i32,
    use_sigmoid: bool,
    norm_topk_prob: bool,
    route_scale: f32,
    moe_top_p: f32,
    moe_min_k: i32,
    shared_gate_w: Option<u64>,
    mlp_hc_post: Option<u64>,
    out_shared_hc_post: Option<u64>,
    broadcast_mlp_post: bool,
    slot_table_layer: u64,
    out_batch_meta: u64,
    shared_gu: Option<SharedGuFusedArgs>,
    m: i32,
) -> L0Result<()> {
    if m == 2 {
        return moe_router_512_topk_m2_with_batch_meta(
            catalog,
            sink,
            x,
            router_w,
            router_bias,
            logits_scratch,
            out_ids,
            out_wts,
            out_k_eff,
            num_experts,
            hidden,
            top_k,
            use_sigmoid,
            norm_topk_prob,
            route_scale,
            moe_top_p,
            moe_min_k,
            shared_gate_w,
            mlp_hc_post,
            out_shared_hc_post,
            broadcast_mlp_post,
            slot_table_layer,
            out_batch_meta,
            shared_gu,
        );
    }
    if !(3..=4).contains(&m)
        || num_experts <= 0
        || num_experts > 512
        || top_k <= 0
        || top_k > 16
        || top_k > num_experts
        || hidden <= 0
        || (hidden % 32) != 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "moe_router_512_topk_mb_with_batch_meta invalid params: m={m}, E={num_experts}, top_k={top_k}, hidden={hidden}"
        )));
    }
    let stage2 = catalog.hot_or_find_esimd(
        Some(HotKernel::MoeRouter512TopkMbStage2Meta {
            m_idx: (m - 3) as usize,
        }),
        KernelUnit::HcQsaPle,
        || format!("launch_moe_router_512_topk_mb_stage2_meta_implILi{m}EE"),
    )?;

    if let Some(sh) = shared_gu {
        moe_router_stage1_with_shared_gu(
            catalog,
            sink,
            x,
            router_w,
            router_bias,
            logits_scratch,
            num_experts,
            hidden,
            sh,
            m,
        )?;
    } else {
        let m_idx = (m - 1) as usize;
        let stage1 = catalog.hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage1 { m_idx }),
            KernelUnit::HcQsaPle,
            |k| {
                let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
                k.execution_env().simd_size == 1
                    && k.name().contains(&pat)
                    && k.name().ends_with("nd_itemILi1EEEE_")
            },
        )?;
        let num_c32 = hidden / 32;
        let n_stage1_wgs = ((num_experts + 7) / 8) as u32;
        let args1 = LaunchArgs::new()
            .scalar_i32(num_c32)
            .scalar_i32(num_experts)
            .scalar_i32(hidden)
            .device_addr(router_w)
            .device_addr(x)
            .device_addr(logits_scratch)
            .device_addr(router_bias.unwrap_or(0));
        sink.launch_kernel(
            stage1,
            GroupSize::d1(32),
            GroupCount::d1(n_stage1_wgs),
            &args1,
            None,
            &[],
        )?;
    }

    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    let n_stage2_wgs = if do_shared { 2u32 } else { 1u32 };
    let args2 = LaunchArgs::new()
        .device_addr(shared_gate_w.unwrap_or(0))
        .scalar_bool(broadcast_mlp_post)
        .device_addr(mlp_hc_post.unwrap_or(0))
        .device_addr(out_shared_hc_post.unwrap_or(0))
        .scalar_i32(hidden)
        .device_addr(x)
        .device_addr(logits_scratch)
        .scalar_i32(num_experts)
        .scalar_bool(use_sigmoid)
        .scalar_i32(top_k)
        .scalar_f32(moe_top_p)
        .scalar_i32(moe_min_k)
        .scalar_bool(norm_topk_prob)
        .scalar_f32(route_scale)
        .device_addr(out_ids)
        .device_addr(out_wts)
        .device_addr(out_k_eff.unwrap_or(0))
        .device_addr(slot_table_layer)
        .device_addr(out_batch_meta);
    sink.launch_kernel(
        stage2,
        GroupSize::d1(64),
        GroupCount::d1(n_stage2_wgs),
        &args2,
        None,
        &[],
    )
}

/// 2-launch chunk-batched MoE router GEMM + exact Top-K + optional shared gate for prefill (`1 <= m <= 512`).
pub fn moe_router_512_topk_prefill<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    out_ids: u64,
    out_wts: u64,
    out_k_eff: Option<u64>,
    num_experts: i32,
    hidden: i32,
    top_k: i32,
    use_sigmoid: bool,
    norm_topk_prob: bool,
    route_scale: f32,
    moe_top_p: f32,
    moe_min_k: i32,
    shared_gate_w: Option<u64>,
    mlp_hc_post: Option<u64>,
    out_shared_hc_post: Option<u64>,
    m: i32,
    broadcast_mlp_post: bool,
) -> L0Result<()> {
    if !(1..=512).contains(&m)
        || !(1..=512).contains(&num_experts)
        || !(1..=16).contains(&top_k)
        || top_k > num_experts
        || hidden <= 0
        || (hidden % 32) != 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "moe_router_512_topk_prefill invalid params: m={m}, E={num_experts}, top_k={top_k}, hidden={hidden}"
        )));
    }
    let stage1 = catalog.hot_or_find(
        Some(HotKernel::MoeRouter512TopkPrefillStage1),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains("launch_moe_router_512_topk_prefill")
                && k.name().contains("nd_itemILi2E")
        },
    )?;
    let stage2 = catalog.hot_or_find(
        Some(HotKernel::MoeRouter512TopkPrefillStage2),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains("launch_moe_router_512_topk_prefill")
                && k.name().contains("nd_itemILi1E")
        },
    )?;

    let num_c32 = hidden / 32;
    let n_m_tiles = (m + 7) / 8;
    let n_e_wgs = (num_experts + 7) / 8;
    let args1 = LaunchArgs::new()
        .scalar_i32(m)
        .scalar_i32(num_c32)
        .scalar_i32(num_experts)
        .scalar_i32(hidden)
        .device_addr(router_w)
        .device_addr(x)
        .device_addr(logits_scratch)
        .device_addr(router_bias.unwrap_or(0));
    sink.launch_kernel(
        stage1,
        GroupSize::new(32, 1, 1),
        GroupCount::new(n_e_wgs as u32, n_m_tiles as u32, 1),
        &args1,
        None,
        &[],
    )?;

    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    let n_stage2_wgs = (m + if do_shared { n_m_tiles } else { 0 }) as u32;
    let args2 = LaunchArgs::new()
        .scalar_i32(m)
        .device_addr(shared_gate_w.unwrap_or(0))
        .scalar_bool(broadcast_mlp_post)
        .device_addr(mlp_hc_post.unwrap_or(0))
        .device_addr(out_shared_hc_post.unwrap_or(0))
        .scalar_i32(hidden)
        .device_addr(x)
        .device_addr(logits_scratch)
        .scalar_i32(num_experts)
        .device_addr(out_ids)
        .scalar_i32(top_k)
        .device_addr(out_wts)
        .scalar_bool(use_sigmoid)
        .scalar_f32(moe_top_p)
        .scalar_i32(moe_min_k)
        .scalar_bool(norm_topk_prob)
        .scalar_f32(route_scale)
        .device_addr(out_k_eff.unwrap_or(0));
    sink.launch_kernel(
        stage2,
        GroupSize::d1(16),
        GroupCount::d1(n_stage2_wgs),
        &args2,
        None,
        &[],
    )
}

/// Batched active-expert `W3A16_G64` Down+Weighted-Accum for decode (`M=1`).
pub fn moe_w3a16_down_accum<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x_mid: u64,
    experts_qw: u64,
    experts_sc: u64,
    active_expert_ids: u64,
    active_expert_weights: u64,
    y: u64,
    num_active: i32,
    hidden: i32,
    inter: i32,
    residual_add: Option<u64>,
    split_k: i32,
) -> L0Result<()> {
    if num_active <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % 64) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "moe_w3a16_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
        )));
    }
    let num_kg = inter / 64;
    let mut sk = if split_k <= 0 {
        if (num_kg % 2) == 0 {
            2
        } else {
            1
        }
    } else {
        split_k.min(4)
    };
    while sk > 1 && num_kg < sk {
        sk /= 2;
    }
    let hot = HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeW3a16DownAccum { sk_idx });
    let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::MoeW3a16, || {
        format!("launch_moe_w3a16_down_accum_implILi{sk}EE")
    })?;
    let schemas = kernel.arg_schemas();

    let wg_tiles = if sk == 1 { 2 } else { 1 };
    let local = (wg_tiles * 8 * sk) as u32;
    let num_n_tiles = hidden / 16;
    let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
    let expert_qw_stride = ((hidden as u64) / 16) * (num_kg as u64) * 96;
    let expert_sc_stride = (hidden as u64) * (num_kg as u64);

    let mut args = LaunchArgs::new()
        .scalar_i32(num_kg)
        .scalar_i32(num_n_tiles)
        .scalar_i32(num_active)
        .device_addr(active_expert_ids)
        .device_addr(active_expert_weights)
        .device_addr(x_mid)
        .scalar_i32(inter)
        .device_addr(experts_qw);
    args = push_u64_schema(args, schemas, 8, expert_qw_stride);
    args = args.device_addr(experts_sc);
    args = push_u64_schema(args, schemas, 10, expert_sc_stride);
    args = args.device_addr(residual_add.unwrap_or(0)).device_addr(y);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(local),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
}
