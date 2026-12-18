//! Cross-architecture Level Zero `.zebin` ESIMD and DPAS kernel dispatch wrappers
//! shared across `flash_next`, `hybrid_moe`, `qwen3_dense`, `qwen38_dense`, `dflash2`, and `inkling`.

use xedeek_l0::{
    ensure_l0_arg, launch_args, AttnGateType, ComputeSink, HotKernel, Kernel, KernelCatalog,
    KernelUnit, L0Result, MoeDownMbHcInjectArgs, MoeDownReduceArgs, MoeDownReduceHcInjectArgs,
    MoeDownReduceHcInjectSharedDnArgs, MoeGroupBufs,
};

/// Compact Level Zero kernel lookup + argument packing + 1D/2D launch macro shared across all
/// engine kernel dispatch modules.
macro_rules! dispatch_kernel {
    ($cat:expr, $sink:expr, hot: $key:expr, 1d($l:expr, $g:expr), [$($args:tt)*]) => {{
        let k = $cat.hot_kernel($key)?;
        $sink.exec_1d(k, ($l) as u32, ($g) as u32, &xedeek_l0::launch_args![$($args)*])
    }};
    ($cat:expr, $sink:expr, hot: $key:expr, 2d($l:expr, $g:expr), [$($args:tt)*]) => {{
        let k = $cat.hot_kernel($key)?;
        $sink.exec_2d(k, $l, $g, &xedeek_l0::launch_args![$($args)*])
    }};
    ($cat:expr, $sink:expr, hot: $key:expr, schemas($s:ident), 1d($l:expr, $g:expr), [$($args:tt)*]) => {{
        let k = $cat.hot_kernel($key)?;
        let $s = k.arg_schemas();
        $sink.exec_1d(k, ($l) as u32, ($g) as u32, &xedeek_l0::launch_args![$($args)*])
    }};
    ($cat:expr, $sink:expr, esimd($unit:expr, $pats:expr), 1d($l:expr, $g:expr), [$($args:tt)*]) => {{
        let k = $crate::kernels::find_esimd_kernel($cat, $unit, $pats)?;
        $sink.exec_1d(k, ($l) as u32, ($g) as u32, &xedeek_l0::launch_args![$($args)*])
    }};
    ($cat:expr, $sink:expr, esimd($unit:expr, $pats:expr), 2d($l:expr, $g:expr), [$($args:tt)*]) => {{
        let k = $crate::kernels::find_esimd_kernel($cat, $unit, $pats)?;
        $sink.exec_2d(k, $l, $g, &xedeek_l0::launch_args![$($args)*])
    }};
    ($cat:expr, $sink:expr, esimd($unit:expr, $pats:expr), schemas($s:ident), 1d($l:expr, $g:expr), [$($args:tt)*]) => {{
        let k = $crate::kernels::find_esimd_kernel($cat, $unit, $pats)?;
        let $s = k.arg_schemas();
        $sink.exec_1d(k, ($l) as u32, ($g) as u32, &xedeek_l0::launch_args![$($args)*])
    }};
}
pub(crate) use dispatch_kernel;

#[inline]
fn clamp_split_k(mut sk: i32, num_kg: i32) -> i32 {
    while sk > 1 && num_kg < sk {
        sk /= 2;
    }
    sk
}

#[inline]
fn check_router_512_dims(
    name: &str,
    m: i32,
    max_m: i32,
    num_experts: i32,
    top_k: i32,
    hidden: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=max_m).contains(&m)
            && (1..=512).contains(&num_experts)
            && (1..=16).contains(&top_k)
            && top_k <= num_experts
            && hidden > 0
            && (hidden % 32) == 0,
        "{name} invalid params: m={m}, E={num_experts}, top_k={top_k}, hidden={hidden}"
    );
    Ok(())
}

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
        let sk = clamp_split_k(if inter <= 512 && num_kg >= 16 { 16 } else { 8 }, num_kg);
        let wg_tiles = if sk <= 4 { 32 / sk } else { 16 / sk };
        return dispatch_kernel!(
            catalog, sink,
            hot: HotKernel::FusedGateUpSiluM1 { sk_idx: HotKernel::silu_m1_sk_idx(sk).unwrap_or(0) },
            1d(wg_tiles * sk, (num_tiles + wg_tiles - 1) / wg_tiles),
            [i32: num_kg, i32: num_tiles, ptr: x, ptr: qw_interleaved, ptr: sc_interleaved, ptr: out_mid]
        );
    }
    if m <= 8 {
        let m2_sk16 = m == 2 && inter <= 512 && num_kg >= 16;
        let sk = clamp_split_k(if m2_sk16 { 16 } else { 8 }, num_kg);
        if m2_sk16 || sk == 8 || sk == 4 {
            let key = if m2_sk16 {
                HotKernel::FusedGateUpSiluVerifyM2Sk16
            } else {
                HotKernel::FusedGateUpSiluVerify {
                    m_idx: (m - 2) as usize,
                    sk8: sk == 8,
                }
            };
            let wg_tiles = if m2_sk16 {
                1
            } else if sk <= 4 {
                16 / sk
            } else {
                2
            };
            return dispatch_kernel!(
                catalog, sink, hot: key,
                1d(wg_tiles * sk, (num_tiles + wg_tiles - 1) / wg_tiles),
                [i32: num_kg, i32: num_tiles, ptr: qw_interleaved, ptr: x, i32: hidden,
                 ptr: sc_interleaved, ptr: out_mid, i32: inter]
            );
        }
    }
    if m >= 24 {
        let (num_m_wgs, num_n_wgs) = ((m + 63) / 64, (num_tiles + 3) / 4);
        return dispatch_kernel!(
            catalog, sink, hot: HotKernel::FusedGateUpSiluPrefillSlm,
            1d(16, num_m_wgs * num_n_wgs),
            [i32: num_n_wgs, i32: num_m_wgs, i32: num_tiles, i32: m, i32: num_kg,
             ptr: sc_interleaved, ptr: qw_interleaved, ptr: x, i32: hidden, ptr: out_mid, i32: inter]
        );
    }
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::FusedGateUpSiluDpas,
        2d((16, 1), (((num_tiles + 15) / 16) as u32, ((m + 7) / 8) as u32)),
        [i32: num_tiles, i32: m, i32: num_kg, ptr: qw_interleaved, ptr: x, i32: hidden,
         ptr: sc_interleaved, ptr: out_mid, i32: inter]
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
    let gate_idx = if has_gate { gate_type as usize } else { 0 };
    let (q_dim, v_dim) = ((num_k_heads as u64) * 128, (num_v_heads as u64) * 128);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::GdnChunkedPrefillStageA { gate_idx },
        2d((32, 1), (1, (num_v_heads * 2) as u32)),
        [i32: num_v_heads / num_k_heads, ptr: a_log, ptr: dt_bias, ptr: rec_state, i32: m,
         ptr: qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim, f32: eps, ptr: a, i32: num_v_heads,
         ptr: b, f32: q_scale, ptr: out, u64: v_dim]
    )?;
    let total_heads = (m as u64) * (num_v_heads as u64);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::GdnChunkedPrefillStageB { gate_idx },
        1d(16, total_heads.div_ceil(16)),
        [u64: total_heads, ptr: out, f32: eps, ptr: norm_w, if has_gate => { opt: z }]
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
    ensure_l0_arg!(
        m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
        "gqa_prefill_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
    );
    let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
    let gate_idx = if has_gate { gate_type as usize } else { 0 };
    let q_wg_tiles = (m + 31) / 32;
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::Gqa256Prefill { gate_idx },
        1d(16, n_heads * q_wg_tiles),
        [i32: q_wg_tiles, i32: n_heads / n_kv_heads, i32: m, i32: pos_start, ptr: q_rot,
         i32: n_heads * 256, ptr: page_table, i32: n_kv_heads, ptr: k_scales, ptr: k_pages,
         ptr: v_pages, ptr: v_scales, if has_gate => { opt: attn_gate }, ptr: attn_out]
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
    ensure_l0_arg!(
        num_v_heads > 0 && hidden > 0 && (hidden % 32) == 0 && m > 0,
        "gdn_ab_proj_f16 invalid dims: nv={num_v_heads}, hidden={hidden}, m={m}"
    );
    let k_local = if (hidden % 1280) == 0 { 40 } else { 16 };
    let mut off = 0i32;
    while off < m {
        let cm = (m - off).min(8);
        dispatch_kernel!(
            catalog, sink,
            hot: HotKernel::GdnAbProjF16 { cm_idx: (cm - 1) as usize, k40: k_local == 40 },
            2d((k_local as u32, 1), (1, num_v_heads as u32)),
            [i32: hidden, ptr: wa, ptr: wb,
             if k_local == 40 => { i32: hidden / 32 },
             ptr: x + (off as u64) * (hidden as u64) * 2,
             if cm > 1 => { i32: num_v_heads },
             ptr: out_a + (off as u64) * (num_v_heads as u64) * 2,
             ptr: out_b + (off as u64) * (num_v_heads as u64) * 2]
        )?;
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
    let base_sk = if split_k <= 0 {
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
    let sk = clamp_split_k(base_sk, num_kg);
    let softcap = gate_cap > 0.0 || up_cap > 0.0;
    let wg_tiles = if sk <= 2 { 32 / sk } else { 16 / sk };
    let (num_tiles, total_tiles) = (inter / 16, num_active * (inter / 16));
    dispatch_kernel!(
        catalog, sink,
        hot: HotKernel::MoeW4a16GateUpSwiglu { sk_idx: HotKernel::moe_gu_sk_idx(sk).unwrap_or(0), softcap },
        schemas(schemas),
        1d(wg_tiles * sk, (total_tiles + wg_tiles - 1) / wg_tiles),
        [i32: num_tiles, i32: total_tiles, ptr: active_expert_ids, i32: num_kg, ptr: experts_qw,
         u64s(schemas): ((2 * inter) as u64 / 16) * (num_kg as u64) * 256,
         ptr: experts_sc, u64s(schemas): ((2 * inter) as u64) * (num_kg as u64), ptr: x,
         if softcap => { f32: gate_cap, f32: up_cap }, ptr: out_mid, i32: inter]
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
    let softcap = gate_cap > 0.0 || up_cap > 0.0;
    let (num_kg, num_tiles) = (hidden / group_size, inter / 16);
    let qw_stride = ((2 * inter) as u64 / 16) * (num_kg as u64) * if is_w3a16 { 96 } else { 256 };
    let sc_stride = ((2 * inter) as u64) * (num_kg as u64);

    if num_groups > 128 {
        let key = if is_w3a16 {
            HotKernel::MoeW3a16GateUpSwigluXmx { softcap }
        } else {
            HotKernel::MoeW4a16GateUpSwigluXmx { softcap }
        };
        let wgs_per_bundle = (num_tiles + 3) / 4;
        return dispatch_kernel!(
            catalog, sink, hot: key, schemas(schemas),
            1d(16, num_groups * wgs_per_bundle),
            [i32: wgs_per_bundle, i32: 1, ptr: group_slots, ptr: group_tok_cnt, i32: 8, i32: num_groups,
             ptr: x, ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
             ptr: group_tok_ids, ptr: group_pair_ids, ptr: out_mid, i32: 8, i32: num_tiles, i32: num_kg,
             i32: inter, i32: hidden, if softcap => { f32: gate_cap, f32: up_cap }]
        );
    }

    let sk = if (num_kg % 8) == 0 {
        8
    } else if (num_kg % 4) == 0 {
        4
    } else {
        1
    };
    let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
    let key = if is_w3a16 {
        HotKernel::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap }
    } else {
        HotKernel::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap }
    };
    let kernel = catalog.hot_kernel(key)?;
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
    let (num_n_tiles, num_kg) = (hidden / 16, inter / if is_w3a16 { 64 } else { 128 });
    let qw_stride = (num_n_tiles as u64) * (num_kg as u64) * if is_w3a16 { 96 } else { 256 };
    let sc_stride = (hidden as u64) * (num_kg as u64);

    if m > 8 {
        let key = if is_w3a16 {
            HotKernel::MoeW3a16DownGroupedXmxStage1
        } else {
            HotKernel::MoeW4a16DownGroupedXmxStage1
        };
        let wgs_per_bundle = (num_n_tiles + 15) / 16;
        return dispatch_kernel!(
            catalog, sink, hot: key, schemas(schemas),
            1d(16, num_groups * wgs_per_bundle),
            [i32: wgs_per_bundle, i32: 1, ptr: group_slots, ptr: group_tok_cnt, i32: 4,
             i32: num_groups, i32: num_n_tiles, ptr: group_pair_ids, i32: 8, i32: inter,
             ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
             i32: num_kg, ptr: x_mid, ptr: group_tok_wts, ptr: pair_out_scratch, i32: hidden]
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
    let key = if is_w3a16 {
        HotKernel::MoeW3a16DownGroupedStage1 {
            sk_idx: HotKernel::moe_dn_sk_idx(sk).unwrap_or(0),
        }
    } else {
        HotKernel::MoeW4a16DownGroupedStage1 {
            sk_idx: HotKernel::moe_dn_grp_sk_idx(sk).unwrap_or(0),
        }
    };
    let wg_tiles = if sk == 5 { 4 } else { 16 / sk };
    let wgs_per_group = (num_n_tiles + wg_tiles - 1) / wg_tiles;
    dispatch_kernel!(
        catalog, sink, hot: key, schemas(schemas),
        1d(wg_tiles * sk, num_groups * wgs_per_group),
        [i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_n_tiles,
         ptr: experts_qw, u64s(schemas): qw_stride, ptr: experts_sc, u64s(schemas): sc_stride,
         i32: num_kg, ptr: group_pair_ids, ptr: group_tok_wts, ptr: x_mid, i32: inter,
         ptr: pair_out_scratch, i32: hidden]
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
            &MoeDownReduceArgs {
                pair_out_half: pair_out_scratch,
                tok_hot_cnt,
                tok_hot_pair_ids,
                y,
                m,
                top_k,
                hidden,
                residual_add,
            },
            None,
            &[],
        );
    }
    let vec64 = (hidden % 64) == 0;
    let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
    let num_vec_tiles = hidden / vec_w;
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::MoeW3a16DownReduceStage2 { vec64 },
        2d((local_w as u32, 1), (((num_vec_tiles + local_w - 1) / local_w) as u32, m as u32)),
        [i32: num_vec_tiles, ptr: tok_hot_cnt, ptr: tok_hot_pair_ids, i32: top_k,
         ptr: pair_out_scratch, i32: hidden, opt: residual_add, ptr: y]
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
        let groups = MoeGroupBufs {
            slots: group_slots,
            tok_cnt: group_tok_cnt,
            tok_ids: group_tok_ids,
            pair_ids: group_pair_ids,
            tok_wts: group_tok_wts,
        };
        return moe.moe_w4a16_down_mb_hc_inject(
            sink,
            &MoeDownMbHcInjectArgs {
                x_mid,
                experts_qw,
                experts_sc,
                groups,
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
                split_k: 0,
            },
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
    if let (Some((shared_mid, shared_dn_qw, shared_dn_sc)), Some(sp)) = (shared_dn, sh_post) {
        return moe.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
            sink,
            &MoeDownReduceHcInjectSharedDnArgs {
                pair_out_scratch,
                tok_hot_cnt,
                tok_hot_pair_ids,
                shared_mid,
                shared_dn_qw,
                shared_dn_sc,
                x_hc,
                mlp_post,
                mlp_post_stride,
                sh_post: sp,
                sh_post_stride,
                m,
                top_k,
                hidden,
                inter,
                split_k: 0,
            },
            None,
            &[],
        );
    }
    moe.moe_w4a16_down_reduce_stage2_hc_inject(
        sink,
        &MoeDownReduceHcInjectArgs {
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
        },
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
    let (router_wgs, num_sh_tiles) = ((num_experts + 3) / 4, shared_gu.sh_inter / 16);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::MoeRouterStage1WithSharedGu { m_idx: (m - 1) as usize },
        1d(16, router_wgs + num_sh_tiles),
        [i32: router_wgs, i32: hidden / 32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
         ptr: logits_scratch, opt: router_bias, i32: hidden / 128, i32: num_sh_tiles,
         ptr: shared_gu.qw, ptr: shared_gu.sc, ptr: shared_gu.out_mid,
         if m >= 2 => { i32: shared_gu.sh_inter }]
    )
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
            let (router_wgs, num_sh_tiles) = ((num_experts + 7) / 8, sh.sh_inter / 16);
            return dispatch_kernel!(
                catalog, sink, hot: HotKernel::MoeRouterStage1SharedGuGateM1,
                1d(16, router_wgs + num_sh_tiles),
                [i32: router_wgs, i32: num_c32, i32: num_experts, ptr: router_w, i32: hidden,
                 ptr: x, ptr: logits_scratch, opt: router_bias, i32: hidden / 128, i32: num_sh_tiles,
                 ptr: sh.qw, ptr: sh.sc, ptr: sh.out_mid]
            );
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
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::MoeRouter512TopkStage1 { m_idx: (m - 1) as usize },
        1d(32, (num_experts + 7) / 8),
        [i32: num_c32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
         ptr: logits_scratch, opt: router_bias]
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
    check_router_512_dims("moe_router_512_topk", m, 8, num_experts, top_k, hidden)?;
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
        let key = if num_experts <= 256 {
            HotKernel::MoeRouterStage2Fast256M1
        } else {
            HotKernel::MoeRouterStage2Fast512M1
        };
        return dispatch_kernel!(
            catalog, sink, hot: key,
            1d(16, 1 + i32::from(do_shared)),
            [opt: shared_gate_w, opt: out_shared_hc_post, opt: mlp_hc_post, i32: num_c32, ptr: x,
             i32: num_experts, ptr: logits_scratch, bool: use_sigmoid, i32: top_k, f32: moe_top_p,
             i32: moe_min_k, bool: norm_topk_prob, f32: route_scale, ptr: out_ids, ptr: out_wts,
             opt: out_k_eff, opt: slot_table_layer, opt: out_hot_slots, opt: out_hot_wts]
        );
    }
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::MoeRouter512TopkStage2 { m_idx: (m - 1) as usize },
        1d(16, m + i32::from(do_shared)),
        [opt: shared_gate_w, bool: broadcast_mlp_post, opt: mlp_hc_post, opt: out_shared_hc_post,
         i32: num_c32, i32: hidden, ptr: x, ptr: logits_scratch, i32: num_experts, ptr: out_ids,
         i32: top_k, ptr: out_wts, bool: use_sigmoid, f32: moe_top_p, i32: moe_min_k,
         bool: norm_topk_prob, f32: route_scale, opt: out_k_eff, opt: slot_table_layer,
         opt: out_hot_slots, opt: out_hot_wts]
    )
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
        m >= 2,
        "moe_router_512_topk_mb_with_batch_meta requires m >= 2 (got {m})"
    );
    check_router_512_dims(
        "moe_router_512_topk_mb_with_batch_meta",
        m,
        4,
        num_experts,
        top_k,
        hidden,
    )?;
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
    let key = if m == 2 {
        HotKernel::MoeRouter512TopkM2Stage2Meta
    } else {
        HotKernel::MoeRouter512TopkMbStage2Meta {
            m_idx: (m - 3) as usize,
        }
    };
    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    dispatch_kernel!(
        catalog, sink, hot: key,
        1d(if m == 2 { 32 } else { 64 }, 1 + i32::from(do_shared)),
        [opt: shared_gate_w, bool: broadcast_mlp_post, opt: mlp_hc_post, opt: out_shared_hc_post,
         i32: hidden, ptr: x, ptr: logits_scratch, i32: num_experts,
         if m == 2 => { ptr: out_ids, i32: top_k, ptr: out_wts, bool: use_sigmoid, f32: moe_top_p, i32: moe_min_k, bool: norm_topk_prob, f32: route_scale },
         if m != 2 => { bool: use_sigmoid, i32: top_k, f32: moe_top_p, i32: moe_min_k, bool: norm_topk_prob, f32: route_scale, ptr: out_ids, ptr: out_wts },
         opt: out_k_eff, ptr: slot_table_layer, ptr: out_batch_meta]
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
    check_router_512_dims(
        "moe_router_512_topk_prefill",
        m,
        512,
        num_experts,
        top_k,
        hidden,
    )?;
    let (n_m_tiles, n_e_wgs) = ((m + 7) / 8, (num_experts + 7) / 8);
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::MoeRouter512TopkPrefillStage1,
        2d((32, 1), (n_e_wgs as u32, n_m_tiles as u32)),
        [i32: m, i32: hidden / 32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
         ptr: logits_scratch, opt: router_bias]
    )?;
    let do_shared = out_shared_hc_post.is_some() && mlp_hc_post.is_some();
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::MoeRouter512TopkPrefillStage2,
        1d(16, m + if do_shared { n_m_tiles } else { 0 }),
        [i32: m, opt: shared_gate_w, bool: broadcast_mlp_post, opt: mlp_hc_post,
         opt: out_shared_hc_post, i32: hidden, ptr: x, ptr: logits_scratch, i32: num_experts,
         ptr: out_ids, i32: top_k, ptr: out_wts, bool: use_sigmoid, f32: moe_top_p, i32: moe_min_k,
         bool: norm_topk_prob, f32: route_scale, opt: out_k_eff]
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
    let base_sk = if split_k <= 0 {
        if (num_kg % 2) == 0 {
            2
        } else {
            1
        }
    } else {
        split_k.min(4)
    };
    let sk = clamp_split_k(base_sk, num_kg);
    let (wg_tiles, num_n_tiles) = (if sk == 1 { 2 } else { 1 }, hidden / 16);
    dispatch_kernel!(
        catalog, sink,
        hot: HotKernel::MoeW3a16DownAccum { sk_idx: HotKernel::moe_dn_sk_idx(sk).unwrap_or(0) },
        schemas(schemas),
        1d(wg_tiles * 8 * sk, (num_n_tiles + wg_tiles - 1) / wg_tiles),
        [i32: num_kg, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
         ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
         u64s(schemas): ((hidden as u64) / 16) * (num_kg as u64) * 96,
         ptr: experts_sc, u64s(schemas): (hidden as u64) * (num_kg as u64), opt: residual_add, ptr: y]
    )
}
