//! Cross-architecture Level Zero `.zebin` ESIMD and DPAS kernel dispatch wrappers
//! shared across `flash_next`, `hybrid_moe`, `qwen3_dense`, `qwen38_dense`, `dflash2`, and `inkling`.

use xedeek_l0::{
    ensure_l0_arg, launch_args, AttnGateType, ComputeSink, HotKernel, Kernel, KernelCatalog,
    KernelUnit, L0Result,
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
    ensure_l0_arg!(
        m > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 128) == 0,
        "fused_w4a16_gate_up_silu invalid dims: m={m}, inter={inter}, hidden={hidden}"
    );
    let (num_kg, num_tiles) = (hidden / 128, inter / 16);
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
        let args = launch_args![i32: num_kg, i32: num_tiles, ptr: x, ptr: qw_interleaved, ptr: sc_interleaved, ptr: out_mid];
        return sink.exec_1d(
            kernel,
            (wg_tiles * sk) as u32,
            ((num_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
        );
    }
    if m <= 8 {
        let m2_sk16 = m == 2 && inter <= 512 && num_kg >= 16;
        let mut sk = if m2_sk16 { 16 } else { 8 };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        if m2_sk16 || sk == 8 || sk == 4 {
            let hot = Some(if m2_sk16 {
                HotKernel::FusedGateUpSiluVerifyM2Sk16
            } else {
                HotKernel::FusedGateUpSiluVerify {
                    m_idx: (m - 2) as usize,
                    sk8: sk == 8,
                }
            });
            let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
                format!("launch_fused_gate_up_silu_verify_slmILi{m}ELi{sk}EE")
            })?;
            let wg_tiles = if m2_sk16 {
                1
            } else if sk <= 4 {
                16 / sk
            } else {
                2
            };
            let args = launch_args![
                i32: num_kg, i32: num_tiles, ptr: qw_interleaved, ptr: x, i32: hidden,
                ptr: sc_interleaved, ptr: out_mid, i32: inter,
            ];
            return sink.exec_1d(
                kernel,
                (wg_tiles * sk) as u32,
                ((num_tiles + wg_tiles - 1) / wg_tiles) as u32,
                &args,
            );
        }
    }
    if m >= 24 {
        let kernel = catalog.hot_or_find_esimd(
            Some(HotKernel::FusedGateUpSiluPrefillSlm),
            KernelUnit::W4a16Gemv,
            || "launch_fused_gate_up_silu_prefill_slmERN".to_owned(),
        )?;
        let (num_m_wgs, num_n_wgs) = ((m + 63) / 64, (num_tiles + 3) / 4);
        let args = launch_args![
            i32: num_n_wgs, i32: num_m_wgs, i32: num_tiles, i32: m, i32: num_kg,
            ptr: sc_interleaved, ptr: qw_interleaved, ptr: x, i32: hidden, ptr: out_mid, i32: inter,
        ];
        return sink.exec_1d(kernel, 16, (num_m_wgs * num_n_wgs) as u32, &args);
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::FusedGateUpSiluDpas),
        KernelUnit::W4a16Gemv,
        || "launch_fused_gate_up_silu_dpasERN".to_owned(),
    )?;
    let args = launch_args![
        i32: num_tiles, i32: m, i32: num_kg, ptr: qw_interleaved, ptr: x, i32: hidden,
        ptr: sc_interleaved, ptr: out_mid, i32: inter,
    ];
    sink.exec_2d(
        kernel,
        (16, 1),
        (((num_tiles + 15) / 16) as u32, ((m + 7) / 8) as u32),
        &args,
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
    ensure_l0_arg!(
        m > 0 && num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads) == 0,
        "gdn_chunked_prefill invalid dims: m={m}, nk={num_k_heads}, nv={num_v_heads}"
    );
    let has_gate = z.is_some() && gate_type != AttnGateType::None;
    let gate_code = if has_gate { gate_type as u32 } else { 0 };
    let gate_idx = gate_code as usize;
    let sym_pat = format!(
        "launch_gdn_chunked_prefill_implILNS_12AttnGateTypeE{gate_code}ELb{}EE",
        usize::from(has_gate)
    );
    let stage_a = catalog.hot_or_find(
        (gate_idx < 3).then_some(HotKernel::GdnChunkedPrefillStageA { gate_idx }),
        KernelUnit::GatedDeltanet,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains(&sym_pat)
                && k.name().contains("nd_itemILi2E")
        },
    )?;
    let stage_b = catalog.hot_or_find(
        (gate_idx < 3).then_some(HotKernel::GdnChunkedPrefillStageB { gate_idx }),
        KernelUnit::GatedDeltanet,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains(&sym_pat)
                && k.name().contains("nd_itemILi1E")
        },
    )?;
    let (q_dim, v_dim) = ((num_k_heads as u64) * 128, (num_v_heads as u64) * 128);
    let args_a = launch_args![
        i32: num_v_heads / num_k_heads, ptr: a_log, ptr: dt_bias, ptr: rec_state, i32: m,
        ptr: qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim, f32: eps, ptr: a, i32: num_v_heads,
        ptr: b, f32: q_scale, ptr: out, u64: v_dim,
    ];
    sink.exec_2d(stage_a, (32, 1), (1, (num_v_heads * 2) as u32), &args_a)?;
    let total_heads = (m as u64) * (num_v_heads as u64);
    let args_b =
        launch_args![u64: total_heads, ptr: out, f32: eps, ptr: norm_w, if has_gate => { opt: z }];
    sink.exec_1d(stage_b, 16, total_heads.div_ceil(16) as u32, &args_b)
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
    ensure_l0_arg!(
        m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
        "gqa_prefill_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
    );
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
    let q_wg_tiles = (m + 31) / 32;
    let args = launch_args![
        i32: q_wg_tiles, i32: n_heads / n_kv_heads, i32: m, i32: pos_start, ptr: q_rot,
        i32: n_heads * 256, ptr: page_table, i32: n_kv_heads, ptr: k_scales, ptr: k_pages,
        ptr: v_pages, ptr: v_scales, if has_gate => { opt: attn_gate }, ptr: attn_out,
    ];
    sink.exec_1d(kernel, 16, (n_heads * q_wg_tiles) as u32, &args)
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
    ensure_l0_arg!(
        num_v_heads > 0 && hidden > 0 && (hidden % 32) == 0 && m > 0,
        "gdn_ab_proj_f16 invalid dims: nv={num_v_heads}, hidden={hidden}, m={m}"
    );
    let k_local = if (hidden % 1280) == 0 { 40 } else { 16 };
    let mut off = 0i32;
    while off < m {
        let cm = (m - off).min(8);
        let kernel = catalog.hot_or_find_esimd(
            Some(HotKernel::GdnAbProjF16 {
                cm_idx: (cm - 1) as usize,
                k40: k_local == 40,
            }),
            KernelUnit::HcQsaPle,
            || format!("launch_gdn_ab_proj_f16_implILi{cm}ELi{k_local}EE"),
        )?;
        let args = launch_args![
            i32: hidden, ptr: wa, ptr: wb,
            if k_local == 40 => { i32: hidden / 32 },
            ptr: x + (off as u64) * (hidden as u64) * 2,
            if cm > 1 => { i32: num_v_heads },
            ptr: out_a + (off as u64) * (num_v_heads as u64) * 2,
            ptr: out_b + (off as u64) * (num_v_heads as u64) * 2,
        ];
        sink.exec_2d(kernel, (k_local as u32, 1), (1, num_v_heads as u32), &args)?;
        off += cm;
    }
    Ok(())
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
    ensure_l0_arg!(
        num_active > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 128) == 0,
        "moe_w4a16_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
    );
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
    let (num_tiles, total_tiles) = (inter / 16, num_active * (inter / 16));
    let args = launch_args![
        i32: num_tiles, i32: total_tiles, ptr: active_expert_ids, i32: num_kg, ptr: experts_qw,
        u64s(schemas): ((2 * inter) as u64 / 16) * (num_kg as u64) * 256,
        ptr: experts_sc, u64s(schemas): ((2 * inter) as u64) * (num_kg as u64), ptr: x,
        if softcap => { f32: gate_cap, f32: up_cap }, ptr: out_mid, i32: inter,
    ];
    sink.exec_1d(
        kernel,
        (wg_tiles * sk) as u32,
        ((total_tiles + wg_tiles - 1) / wg_tiles) as u32,
        &args,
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
    ensure_l0_arg!(
        inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % group_size) == 0,
        "moe_gate_up_swiglu_grouped invalid dims: inter={inter}, hidden={hidden}"
    );
    let unit = if is_w3a16 {
        KernelUnit::MoeW3a16
    } else {
        KernelUnit::MoeW4a16
    };
    let softcap = gate_cap > 0.0 || up_cap > 0.0;
    let sc_tag = if softcap { "Lb1" } else { "Lb0" };
    let (num_kg, num_tiles) = (hidden / group_size, inter / 16);
    let qw_stride = ((2 * inter) as u64 / 16) * (num_kg as u64) * if is_w3a16 { 96 } else { 256 };
    let sc_stride = ((2 * inter) as u64) * (num_kg as u64);

    if num_groups > 128 {
        let hot = if is_w3a16 {
            HotKernel::MoeW3a16GateUpSwigluXmx { softcap }
        } else {
            HotKernel::MoeW4a16GateUpSwigluXmx { softcap }
        };
        let kernel = catalog.hot_or_find_esimd(Some(hot), unit, || {
            format!(
                "launch_moe_{}_gate_up_swiglu_xmx_implI{sc_tag}EE",
                if is_w3a16 { "w3a16" } else { "w4a16" }
            )
        })?;
        let schemas = kernel.arg_schemas();
        let wgs_per_bundle = (num_tiles + 3) / 4;
        let args = launch_args![
            i32: wgs_per_bundle, i32: 1, ptr: group_slots, ptr: group_tok_cnt, i32: 8, i32: num_groups,
            ptr: x, ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
            ptr: group_tok_ids, ptr: group_pair_ids, ptr: out_mid, i32: 8, i32: num_tiles, i32: num_kg,
            i32: inter, i32: hidden, if softcap => { f32: gate_cap, f32: up_cap },
        ];
        return sink.exec_1d(kernel, 16, (num_groups * wgs_per_bundle) as u32, &args);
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
        let pfx = if is_w3a16 { "w3a16_" } else { "" };
        format!("launch_moe_{pfx}gate_up_swiglu_grouped_implILi{sk}E{sc_tag}EE")
    })?;
    let schemas = kernel.arg_schemas();
    let wg_tiles = if sk == 1 { 16 } else { 16 / sk };
    let wgs_per_group = (num_tiles + wg_tiles - 1) / wg_tiles;
    let has_num_groups = schemas.len() == 16 + 2 * usize::from(softcap);
    let args = if has_num_groups {
        launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_groups, ptr: x,
            ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
            ptr: group_tok_ids, ptr: group_pair_ids, ptr: out_mid, i32: num_tiles, i32: num_kg,
            i32: inter, i32: hidden, if softcap => { f32: gate_cap, f32: up_cap },
        ]
    } else if !is_w3a16 {
        launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_tiles,
            ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
            i32: num_kg, ptr: group_tok_ids, ptr: group_pair_ids,
            if softcap => { f32: gate_cap, f32: up_cap },
            ptr: out_mid, i32: inter, ptr: x, i32: hidden,
        ]
    } else {
        launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_tiles,
            ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
            i32: num_kg, ptr: group_tok_ids, ptr: group_pair_ids, ptr: x, i32: hidden,
            ptr: out_mid, i32: inter, if softcap => { f32: gate_cap, f32: up_cap },
        ]
    };
    sink.exec_1d(kernel, 16, (num_groups * wgs_per_group) as u32, &args)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal grouped MoE down stage-1 dispatcher"
)]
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
    let unit = if is_w3a16 {
        KernelUnit::MoeW3a16
    } else {
        KernelUnit::MoeW4a16
    };
    let tag = if is_w3a16 { "w3a16" } else { "w4a16" };
    let (num_n_tiles, num_kg) = (hidden / 16, inter / if is_w3a16 { 64 } else { 128 });
    let qw_stride = (num_n_tiles as u64) * (num_kg as u64) * if is_w3a16 { 96 } else { 256 };
    let sc_stride = (hidden as u64) * (num_kg as u64);

    if m > 8 {
        let hot = if is_w3a16 {
            HotKernel::MoeW3a16DownGroupedXmxStage1
        } else {
            HotKernel::MoeW4a16DownGroupedXmxStage1
        };
        let kernel = catalog.hot_or_find_esimd(Some(hot), unit, || {
            format!("launch_moe_{tag}_down_grouped_xmx_stage1ERN")
        })?;
        let schemas = kernel.arg_schemas();
        let wgs_per_bundle = (num_n_tiles + 15) / 16;
        let args = launch_args![
            i32: wgs_per_bundle, i32: 1, ptr: group_slots, ptr: group_tok_cnt, i32: 4,
            i32: num_groups, i32: num_n_tiles, ptr: group_pair_ids, i32: 8, i32: inter,
            ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
            i32: num_kg, ptr: x_mid, ptr: group_tok_wts, ptr: pair_out_scratch, i32: hidden,
        ];
        return sink.exec_1d(kernel, 16, (num_groups * wgs_per_bundle) as u32, &args);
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
        format!("launch_moe_{tag}_down_grouped_stage1ILi{sk}EE")
    })?;
    let schemas = kernel.arg_schemas();
    let wg_tiles = if sk == 5 { 4 } else { 16 / sk };
    let wgs_per_group = (num_n_tiles + wg_tiles - 1) / wg_tiles;
    let args = launch_args![
        i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_n_tiles,
        ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
        i32: num_kg, ptr: group_pair_ids, ptr: group_tok_wts, ptr: x_mid, i32: inter,
        ptr: pair_out_scratch, i32: hidden,
    ];
    sink.exec_1d(
        kernel,
        (wg_tiles * sk) as u32,
        (num_groups * wgs_per_group) as u32,
        &args,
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
    ensure_l0_arg!(
        m > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % group_size) == 0,
        "moe_down_grouped_accum invalid dims: m={m}, hidden={hidden}, inter={inter}"
    );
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
    if !is_w3a16 {
        return xedeek_l0::MoeKernels::new(catalog).moe_w4a16_down_reduce_stage2(
            sink,
            pair_out_scratch,
            tok_hot_cnt,
            tok_hot_pair_ids,
            y,
            m,
            top_k,
            hidden,
            residual_add,
            None,
            &[],
        );
    }
    let vec64 = (hidden % 64) == 0;
    let red_k = catalog.hot_or_find(
        Some(HotKernel::MoeW3a16DownReduceStage2 { vec64 }),
        KernelUnit::MoeW3a16,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains("launch_moe_w3a16_down_reduce_stage2ERN")
                && (k.name().ends_with("0_") != vec64)
        },
    )?;
    let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
    let num_vec_tiles = hidden / vec_w;
    let args2 = launch_args![
        i32: num_vec_tiles, ptr: tok_hot_cnt, ptr: tok_hot_pair_ids, i32: top_k,
        ptr: pair_out_scratch, i32: hidden, opt: residual_add, ptr: y,
    ];
    sink.exec_2d(
        red_k,
        (local_w as u32, 1),
        (((num_vec_tiles + local_w - 1) / local_w) as u32, m as u32),
        &args2,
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
    ensure_l0_arg!(
        m > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 128) == 0,
        "moe_w4a16_down_grouped_accum_hc_inject invalid dims: m={m}, hidden={hidden}, inter={inter}"
    );
    let moe = xedeek_l0::MoeKernels::new(catalog);
    if (2..=4).contains(&m) {
        return moe.moe_w4a16_down_mb_hc_inject(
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
        return moe.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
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
    moe.moe_w4a16_down_reduce_stage2_hc_inject(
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
    ensure_l0_arg!(
        (1..=512).contains(&num_experts)
            && hidden > 0
            && (hidden % 128) == 0
            && shared_gu.sh_inter > 0
            && (shared_gu.sh_inter % 16) == 0
            && (1..=4).contains(&m),
        "moe_router_stage1_with_shared_gu invalid params: E={num_experts}, hidden={hidden}, sh_inter={}, m={m}",
        shared_gu.sh_inter
    );
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::MoeRouterStage1WithSharedGu {
            m_idx: (m - 1) as usize,
        }),
        KernelUnit::HcQsaPle,
        || format!("launch_moe_router_stage1_with_shared_gu_implILi{m}EE"),
    )?;
    let (router_wgs, num_sh_tiles) = ((num_experts + 3) / 4, shared_gu.sh_inter / 16);
    let args = launch_args![
        i32: router_wgs, i32: hidden / 32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
        ptr: logits_scratch, opt: router_bias, i32: hidden / 128, i32: num_sh_tiles,
        ptr: shared_gu.qw, ptr: shared_gu.sc, ptr: shared_gu.out_mid,
        if m >= 2 => { i32: shared_gu.sh_inter },
    ];
    sink.exec_1d(kernel, 16, (router_wgs + num_sh_tiles) as u32, &args)
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared MoE router stage-1 helper"
)]
fn launch_router_512_stage1<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    router_w: u64,
    router_bias: Option<u64>,
    logits_scratch: u64,
    num_experts: i32,
    hidden: i32,
    shared_gu: Option<SharedGuFusedArgs>,
    m: i32,
) -> L0Result<()> {
    let num_c32 = hidden / 32;
    if m == 1 {
        if let Some(sh) =
            shared_gu.filter(|sh| (hidden % 128) == 0 && sh.sh_inter > 0 && (sh.sh_inter % 16) == 0)
        {
            let k_s1 = catalog.hot_or_find_esimd(
                Some(HotKernel::MoeRouterStage1SharedGuGateM1),
                KernelUnit::HcQsaPle,
                || "launch_moe_router_stage1_shared_gu_gate_m1ERN".to_owned(),
            )?;
            let (router_wgs, num_sh_tiles) = ((num_experts + 7) / 8, sh.sh_inter / 16);
            let args1 = launch_args![
                i32: router_wgs, i32: num_c32, i32: num_experts, ptr: router_w, i32: hidden,
                ptr: x, ptr: logits_scratch, opt: router_bias, i32: hidden / 128, i32: num_sh_tiles,
                ptr: sh.qw, ptr: sh.sc, ptr: sh.out_mid,
            ];
            return sink.exec_1d(k_s1, 16, (router_wgs + num_sh_tiles) as u32, &args1);
        }
    }
    if let Some(sh) = shared_gu {
        return moe_router_stage1_with_shared_gu(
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
        );
    }
    let stage1 = catalog.hot_or_find(
        Some(HotKernel::MoeRouter512TopkStage1 {
            m_idx: (m - 1) as usize,
        }),
        KernelUnit::HcQsaPle,
        |k| {
            let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
            k.execution_env().simd_size == 1
                && k.name().contains(&pat)
                && k.name().ends_with("nd_itemILi1EEEE_")
        },
    )?;
    let args1 = launch_args![
        i32: num_c32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
        ptr: logits_scratch, opt: router_bias,
    ];
    sink.exec_1d(stage1, 32, ((num_experts + 7) / 8) as u32, &args1)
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

/// 2-stage MoE router GEMV + Top-K + optional fused `hot_pack` slot mapping.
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
    ensure_l0_arg!(
        (1..=512).contains(&num_experts)
            && (1..=16).contains(&top_k)
            && top_k <= num_experts
            && hidden > 0
            && (hidden % 32) == 0
            && (1..=8).contains(&m),
        "moe_router_512_topk invalid params: E={num_experts}, top_k={top_k}, hidden={hidden}, m={m}"
    );
    let (num_c32, do_shared) = (
        hidden / 32,
        out_shared_hc_post.is_some() && mlp_hc_post.is_some(),
    );
    launch_router_512_stage1(
        catalog,
        sink,
        x,
        router_w,
        router_bias,
        logits_scratch,
        num_experts,
        hidden,
        shared_gu,
        m,
    )?;
    if m == 1 {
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
        let args2 = launch_args![
            opt: shared_gate_w, opt: out_shared_hc_post, opt: mlp_hc_post, i32: num_c32, ptr: x,
            i32: num_experts, ptr: logits_scratch, bool: use_sigmoid, i32: top_k, f32: moe_top_p,
            i32: moe_min_k, bool: norm_topk_prob, f32: route_scale, ptr: out_ids, ptr: out_wts,
            opt: out_k_eff, opt: slot_table_layer, opt: out_hot_slots, opt: out_hot_wts,
        ];
        return sink.exec_1d(k_s2, 16, 1 + u32::from(do_shared), &args2);
    }
    let stage2 = catalog.hot_or_find(
        Some(HotKernel::MoeRouter512TopkStage2 {
            m_idx: (m - 1) as usize,
        }),
        KernelUnit::HcQsaPle,
        |k| {
            let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
            k.execution_env().simd_size == 1
                && k.name().contains(&pat)
                && k.name().ends_with("nd_itemILi1EEEE0_")
        },
    )?;
    let args2 = launch_args![
        opt: shared_gate_w, bool: broadcast_mlp_post, opt: mlp_hc_post, opt: out_shared_hc_post,
        i32: num_c32, i32: hidden, ptr: x, ptr: logits_scratch, i32: num_experts, ptr: out_ids,
        i32: top_k, ptr: out_wts, bool: use_sigmoid, f32: moe_top_p, i32: moe_min_k,
        bool: norm_topk_prob, f32: route_scale, opt: out_k_eff, opt: slot_table_layer,
        opt: out_hot_slots, opt: out_hot_wts,
    ];
    sink.exec_1d(stage2, 16, (m + i32::from(do_shared)) as u32, &args2)
}

/// 2-stage `M=2..4` MoE router GEMV + fused Top-K + `DeviceHotBatchMeta` builder.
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
    ensure_l0_arg!(
        (2..=4).contains(&m)
            && (1..=512).contains(&num_experts)
            && (1..=16).contains(&top_k)
            && top_k <= num_experts
            && hidden > 0
            && (hidden % 32) == 0,
        "moe_router_512_topk_mb_with_batch_meta invalid params: m={m}, E={num_experts}, top_k={top_k}, hidden={hidden}"
    );
    let stage2 = if m == 2 {
        catalog.hot_or_find_esimd(
            Some(HotKernel::MoeRouter512TopkM2Stage2Meta),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_512_topk_m2_stage2_metaERN".to_owned(),
        )?
    } else {
        catalog.hot_or_find_esimd(
            Some(HotKernel::MoeRouter512TopkMbStage2Meta {
                m_idx: (m - 3) as usize,
            }),
            KernelUnit::HcQsaPle,
            || format!("launch_moe_router_512_topk_mb_stage2_meta_implILi{m}EE"),
        )?
    };
    launch_router_512_stage1(
        catalog,
        sink,
        x,
        router_w,
        router_bias,
        logits_scratch,
        num_experts,
        hidden,
        shared_gu,
        m,
    )?;
    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    let args2 = launch_args![
        opt: shared_gate_w, bool: broadcast_mlp_post, opt: mlp_hc_post, opt: out_shared_hc_post,
        i32: hidden, ptr: x, ptr: logits_scratch, i32: num_experts,
        if m == 2 => { ptr: out_ids, i32: top_k, ptr: out_wts, bool: use_sigmoid, f32: moe_top_p, i32: moe_min_k, bool: norm_topk_prob, f32: route_scale },
        if m != 2 => { bool: use_sigmoid, i32: top_k, f32: moe_top_p, i32: moe_min_k, bool: norm_topk_prob, f32: route_scale, ptr: out_ids, ptr: out_wts },
        opt: out_k_eff, ptr: slot_table_layer, ptr: out_batch_meta,
    ];
    sink.exec_1d(
        stage2,
        if m == 2 { 32 } else { 64 },
        1 + u32::from(do_shared),
        &args2,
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
    ensure_l0_arg!(
        (1..=512).contains(&m)
            && (1..=512).contains(&num_experts)
            && (1..=16).contains(&top_k)
            && top_k <= num_experts
            && hidden > 0
            && (hidden % 32) == 0,
        "moe_router_512_topk_prefill invalid params: m={m}, E={num_experts}, top_k={top_k}, hidden={hidden}"
    );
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
    let (n_m_tiles, n_e_wgs) = ((m + 7) / 8, (num_experts + 7) / 8);
    let args1 = launch_args![
        i32: m, i32: hidden / 32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
        ptr: logits_scratch, opt: router_bias,
    ];
    sink.exec_2d(stage1, (32, 1), (n_e_wgs as u32, n_m_tiles as u32), &args1)?;
    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    let args2 = launch_args![
        i32: m, opt: shared_gate_w, bool: broadcast_mlp_post, opt: mlp_hc_post,
        opt: out_shared_hc_post, i32: hidden, ptr: x, ptr: logits_scratch, i32: num_experts,
        ptr: out_ids, i32: top_k, ptr: out_wts, bool: use_sigmoid, f32: moe_top_p, i32: moe_min_k,
        bool: norm_topk_prob, f32: route_scale, opt: out_k_eff,
    ];
    sink.exec_1d(
        stage2,
        16,
        (m + if do_shared { n_m_tiles } else { 0 }) as u32,
        &args2,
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
    ensure_l0_arg!(
        num_active > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 64) == 0,
        "moe_w3a16_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
    );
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
    let (wg_tiles, num_n_tiles) = (if sk == 1 { 2 } else { 1 }, hidden / 16);
    let args = launch_args![
        i32: num_kg, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
        ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
        u64s(schemas): ((hidden as u64) / 16) * (num_kg as u64) * 96,
        ptr: experts_sc, u64s(schemas): (hidden as u64) * (num_kg as u64), opt: residual_add, ptr: y,
    ];
    sink.exec_1d(
        kernel,
        (wg_tiles * 8 * sk) as u32,
        ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
        &args,
    )
}
