//! Cross-quantization (`W4A16G128`, `W4A16G32Asym`, `Q8G128`, `NVFP4_G16`, `W3A16G64`) linear,
//! QKV, Gate+Up+SwiGLU, and MoE kernel dispatch helpers and [`LinearWeight`] arena upload.

pub use xedeek_core::WeightQuant;

use xedeek_hf::PackedLinear;
use xedeek_l0::{ComputeSink, DeviceArena, ImmediateList, KernelCatalog, L0Error, L0Result};

use crate::causal_target::{
    nvfp4_qkv_part_byte_offsets, qkv_scales_equal, upload_bytes_arena, DenseNvfp4SeqBuf, DevSlice,
    ExpertQuant, UploadStagingRing,
};
use crate::EngineError;

/// Device-resident linear projection weight `[out_features, in_features]`.
#[derive(Debug, Clone, Copy)]
pub struct LinearWeight {
    /// Weight storage format.
    pub quant: WeightQuant,
    /// Weight device slice.
    pub w: DevSlice,
    /// Group scale device slice (null for raw FP16).
    pub s: DevSlice,
    /// Per-tensor FP32 global scale (`weight_scale_2`) for `Nvfp4G16` (`1.0` otherwise).
    pub global_scale: f32,
    /// Output projection width (`N`).
    pub out_features: i32,
    /// Input projection width (`K`).
    pub in_features: i32,
}

impl Default for LinearWeight {
    fn default() -> Self {
        Self {
            quant: WeightQuant::W4A16G128,
            w: DevSlice::null(),
            s: DevSlice::null(),
            global_scale: 1.0,
            out_features: 0,
            in_features: 0,
        }
    }
}

/// Uploads a [`PackedLinear`]'s weight and scale bytes into `(w_dst, s_dst)` and returns a
/// [`LinearWeight`] ready for kernel dispatch.
pub(crate) fn upload_packed_linear_arena(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    packed: &PackedLinear,
    w_dst: DevSlice,
    s_dst: DevSlice,
) -> Result<LinearWeight, EngineError> {
    upload_bytes_arena(arena, list, ring, w_dst, packed.qweight_bytes())?;
    upload_bytes_arena(arena, list, ring, s_dst, packed.scale_bytes())?;
    Ok(LinearWeight {
        quant: WeightQuant::from_tensor_dtype(packed.dtype())?,
        w: w_dst,
        s: s_dst,
        global_scale: packed.global_scale(),
        out_features: packed.rows() as i32,
        in_features: packed.cols() as i32,
    })
}

impl LinearWeight {
    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T`.
    pub fn linear_f16<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        x: u64,
        out: u64,
        m: i32,
    ) -> L0Result<()> {
        self.linear_f16_residual(catalog, sink, x, out, m, None)
    }

    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T + residual_add`.
    pub fn linear_f16_residual<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        x: u64,
        out: u64,
        m: i32,
        residual_add: Option<u64>,
    ) -> L0Result<()> {
        dispatch_linear_residual(
            catalog,
            sink,
            self.quant,
            x,
            self.w.addr,
            self.s.addr,
            self.global_scale,
            out,
            m,
            self.out_features,
            self.in_features,
            residual_add,
        )
    }
}

/// Dispatches fused `W4A16` split linear for GDN `in_proj_qkv` + optional `in_proj_z`,
/// falling back to separate `linear_f16` launches for non-`W4A16` projections.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors fused GDN in_proj_qkv + in_proj_z kernel operands"
)]
pub(crate) fn dispatch_gdn_qkv_z<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qkv: &LinearWeight,
    z: Option<&LinearWeight>,
    x: u64,
    y_qkv: u64,
    y_z: u64,
    m: i32,
) -> L0Result<()> {
    let w4 = WeightQuant::W4A16G128;
    if qkv.quant == w4 && z.is_none_or(|zw| zw.quant == w4) {
        let (yz, n1) = z.map_or((0, 0), |zw| (y_z, zw.out_features));
        return xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear_split(
            sink,
            &xedeek_l0::W4a16LinearSplitArgs {
                x,
                qweight: qkv.w.addr,
                scales: qkv.s.addr,
                y0: y_qkv,
                n0: qkv.out_features,
                y1: yz,
                n1,
                y2: 0,
                n2: 0,
                m,
                k: qkv.in_features,
            },
            None,
            &[],
        );
    }
    qkv.linear_f16(catalog, sink, x, y_qkv, m)?;
    if let Some(zw) = z {
        zw.linear_f16(catalog, sink, x, y_z, m)?;
    }
    Ok(())
}

/// Unified linear dispatch without residual add.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat linear projection operands across quantization formats"
)]
pub(crate) fn dispatch_linear_f16<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    w: u64,
    s: u64,
    global_scale: f32,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
) -> L0Result<()> {
    dispatch_linear_residual(
        catalog,
        sink,
        quant,
        x,
        w,
        s,
        global_scale,
        y,
        m,
        n,
        k,
        None,
    )
}

/// Unified linear dispatch with optional residual add.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat linear projection operands across quantization formats"
)]
pub(crate) fn dispatch_linear_residual<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    w: u64,
    s: u64,
    global_scale: f32,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
    residual_add: Option<u64>,
) -> L0Result<()> {
    match quant {
        WeightQuant::F16 => xedeek_l0::W4a16Kernels::new(catalog).f16_linear(
            sink,
            &xedeek_l0::F16LinearArgs {
                x,
                weight: w,
                out: y,
                m,
                n,
                k,
                epilogue: xedeek_l0::F16Epilogue::Linear {
                    residual: residual_add,
                },
            },
            None,
            &[],
        ),
        WeightQuant::W4A16G128 => xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
            sink,
            x,
            w,
            s,
            y,
            m,
            n,
            k,
            residual_add,
            None,
            &[],
        ),
        WeightQuant::W4A16G32Asym => xedeek_l0::W4a16G32AsymKernels::new(catalog)
            .w4a16_g32_asym_linear(sink, x, w, s, y, m, n, k, residual_add, None, &[]),
        WeightQuant::Q8G128 => xedeek_l0::W4a16Kernels::new(catalog)
            .q8_g128_linear_f16_bias_residual(
                sink,
                &xedeek_l0::Q8LinearArgs {
                    x,
                    qweight: w,
                    scales: s,
                    out: y,
                    m,
                    out_features: n,
                    in_features: k,
                    bias: None,
                    residual_add,
                },
                None,
                &[],
            ),
        WeightQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog).nvfp4_linear(
            sink,
            x,
            w,
            s,
            global_scale,
            y,
            m,
            n,
            k,
            residual_add,
            None,
            &[],
        ),
    }
}

/// Dispatches `NVFP4_G16` QKV projection with per-part `[q_s2, k_s2, v_s2]` global scales on any
/// [`ComputeSink`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat QKV linear projection operands with per-part global scales"
)]
pub(crate) fn dispatch_qkv_nvfp4<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    qkv_w: u64,
    qkv_s: u64,
    qkv_gs: [f32; 3],
    y: u64,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    let qkv_dim = q_dim + 2 * kv_dim;
    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    if qkv_scales_equal(qkv_gs) {
        return nv.nvfp4_linear(
            sink,
            x,
            qkv_w,
            qkv_s,
            qkv_gs[0],
            y,
            m,
            qkv_dim,
            hidden,
            None,
            None,
            &[],
        );
    }
    let (k_qw_off, v_qw_off, k_sc_off, v_sc_off) =
        nvfp4_qkv_part_byte_offsets(q_dim as usize, kv_dim as usize, hidden as usize);
    let (x_row_b, y_row_b, q_b, kv_b) = (
        (hidden as u64) * 2,
        (qkv_dim as u64) * 2,
        (q_dim as u64) * 2,
        (kv_dim as u64) * 2,
    );
    let parts = [
        (0u64, 0u64, qkv_gs[0], 0u64, q_dim),
        (k_qw_off, k_sc_off, qkv_gs[1], q_b, kv_dim),
        (v_qw_off, v_sc_off, qkv_gs[2], q_b + kv_b, kv_dim),
    ];
    for t in 0..(m as u64) {
        let (xt, yt) = (x + t * x_row_b, y + t * y_row_b);
        for (qw_o, sc_o, gs, y_o, n) in parts {
            nv.nvfp4_linear(
                sink,
                xt,
                qkv_w + qw_o,
                qkv_s + sc_o,
                gs,
                yt + y_o,
                1,
                n,
                hidden,
                None,
                None,
                &[],
            )?;
        }
    }
    Ok(())
}

/// Dispatches `NVFP4_G16` QKV projection for `m >= 9` prefill using planar XMX DPAS GEMMs into
/// `planar_scratch` followed by `copy_d2d_arena` row-interleaving into `d_qkv` when scales differ.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat QKV prefill dispatch with arena-backed planar scratch"
)]
pub(crate) fn dispatch_qkv_nvfp4_arena(
    catalog: &KernelCatalog,
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    x: u64,
    qkv_w: u64,
    qkv_s: u64,
    qkv_gs: [f32; 3],
    d_qkv: DevSlice,
    planar_scratch: Option<DevSlice>,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    let Some(scratch) = (!qkv_scales_equal(qkv_gs) && m > 8)
        .then_some(planar_scratch)
        .flatten()
        .filter(|s| s.addr != 0)
    else {
        return dispatch_qkv_nvfp4(
            catalog, list, x, qkv_w, qkv_s, qkv_gs, d_qkv.addr, m, q_dim, kv_dim, hidden,
        );
    };
    let (m_u, q_u, kv_u) = (m as usize, q_dim as usize, kv_dim as usize);
    let (q_row_b, kv_row_b, qkv_row_b) = (q_u * 2, kv_u * 2, (q_u + 2 * kv_u) * 2);
    let (k_qw_off, v_qw_off, k_sc_off, v_sc_off) =
        nvfp4_qkv_part_byte_offsets(q_u, kv_u, hidden as usize);

    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    let planes = [
        (scratch, 0u64, 0u64, qkv_gs[0], q_dim, q_row_b, 0usize),
        (
            scratch.offset_bytes(m_u * q_row_b),
            k_qw_off,
            k_sc_off,
            qkv_gs[1],
            kv_dim,
            kv_row_b,
            q_row_b,
        ),
        (
            scratch.offset_bytes(m_u * (q_row_b + kv_row_b)),
            v_qw_off,
            v_sc_off,
            qkv_gs[2],
            kv_dim,
            kv_row_b,
            q_row_b + kv_row_b,
        ),
    ];
    for (plane, qw_o, sc_o, gs, n, _, _) in planes {
        nv.nvfp4_linear(
            list,
            x,
            qkv_w + qw_o,
            qkv_s + sc_o,
            gs,
            plane.addr,
            m,
            n,
            hidden,
            None,
            None,
            &[],
        )?;
    }
    for t in 0..m_u {
        let dst_row = d_qkv.offset_bytes(t * qkv_row_b);
        for (plane, _, _, _, _, row_b, dst_off) in planes {
            let (dst, src) = (dst_row.offset_bytes(dst_off), plane.offset_bytes(t * row_b));
            list.copy_d2d_arena(
                arena,
                dst.alloc,
                dst.inner_off,
                src.alloc,
                src.inner_off,
                row_b,
                None,
                &[],
            )?;
        }
    }
    Ok(())
}

/// Dispatches dense or shared-expert interleaved `NVFP4_G16` Gate+Up+SwiGLU via the native
/// 1-expert MoE NVFP4 kernels (`[gate_s2, up_s2]` device FP32 pair).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Gate+Up+SwiGLU operands and static index sequence buffer"
)]
pub(crate) fn dispatch_dense_gate_up_swiglu_nvfp4<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    gu_w: u64,
    gu_s: u64,
    gu_gs_pair: u64,
    seq_buf: &DenseNvfp4SeqBuf,
    out_mid: u64,
    m: i32,
    inter: i32,
    hidden: i32,
) -> L0Result<()> {
    if m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dispatch_dense_gate_up_swiglu_nvfp4 requires m > 0 (got {m})"
        )));
    }
    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    if m == 1 {
        return nv.moe_nvfp4_gate_up_swiglu(
            sink,
            &xedeek_l0::MoeNvfp4GateUpArgs {
                x,
                experts_qw: gu_w,
                experts_sc: gu_s,
                experts_global_scales: gu_gs_pair,
                active_expert_ids: seq_buf.seq_addr(),
                out_mid,
                num_active: 1,
                inter,
                hidden,
                gate_cap: 0.0,
                up_cap: 0.0,
                split_k: 0,
            },
            None,
            &[],
        );
    }
    let cnt_addr = seq_buf.count_addr(m as usize)?;
    nv.moe_nvfp4_gate_up_swiglu_grouped(
        sink,
        &xedeek_l0::MoeNvfp4GateUpGroupedArgs {
            x,
            experts_qw: gu_w,
            experts_sc: gu_s,
            experts_global_scales: gu_gs_pair,
            groups: xedeek_l0::MoeGroupBufs {
                slots: seq_buf.seq_addr(),
                tok_cnt: cnt_addr,
                tok_ids: seq_buf.seq_addr(),
                pair_ids: seq_buf.seq_addr(),
                tok_wts: 0,
            },
            out_mid,
            num_groups: 1,
            group_stride: m,
            inter,
            hidden,
            gate_cap: 0.0,
            up_cap: 0.0,
        },
        None,
        &[],
    )
}

/// Dispatches Gate+Up+SwiGLU for dense MLPs and shared experts.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat shared-expert Gate+Up+SwiGLU operands"
)]
pub(crate) fn dispatch_shared_gu_silu<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    w: u64,
    s: u64,
    gs_pair: u64,
    seq_buf: Option<&DenseNvfp4SeqBuf>,
    out_mid: u64,
    m: i32,
    inter: i32,
    hidden: i32,
) -> Result<(), EngineError> {
    match quant {
        WeightQuant::Nvfp4G16 => {
            let seq =
                seq_buf.ok_or_else(|| EngineError::Runtime("missing DenseNvfp4SeqBuf".into()))?;
            dispatch_dense_gate_up_swiglu_nvfp4(
                catalog, sink, x, w, s, gs_pair, seq, out_mid, m, inter, hidden,
            )?;
        }
        WeightQuant::F16 => xedeek_l0::W4a16Kernels::new(catalog).f16_linear(
            sink,
            &xedeek_l0::F16LinearArgs {
                x,
                weight: w,
                out: out_mid,
                m,
                n: inter,
                k: hidden,
                epilogue: xedeek_l0::F16Epilogue::GateUpSilu,
            },
            None,
            &[],
        )?,
        WeightQuant::Q8G128 => {
            // Q8 and FP16 store complete gate rows followed by complete up rows.
            let (n, k) = (inter as usize, hidden as usize);
            xedeek_l0::W4a16Kernels::new(catalog).q8_g128_gate_up_silu_f16(
                sink,
                &xedeek_l0::Q8GateUpSiluArgs {
                    x,
                    gate_qw: w,
                    gate_sc: s,
                    up_qw: w + quant.qweight_bytes(n, k) as u64,
                    up_sc: s + quant.scale_bytes(n, k) as u64,
                    out: out_mid,
                    m,
                    inter_features: inter,
                    in_features: hidden,
                },
                None,
                &[],
            )?;
        }
        WeightQuant::W4A16G32Asym => {
            xedeek_l0::W4a16G32AsymKernels::new(catalog).w4a16_g32_asym_fused_gate_up_silu(
                sink,
                x,
                w,
                s,
                out_mid,
                m,
                inter,
                hidden,
                None,
                &[],
            )?;
        }
        WeightQuant::W4A16G128 => {
            crate::kernels::fused_w4a16_gate_up_silu(
                catalog, sink, x, w, s, out_mid, m, inter, hidden,
            )?;
        }
    }
    Ok(())
}

/// Dispatches `M=1` MoE Gate+Up+SwiGLU (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, or `Nvfp4G16`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat M=1 MoE Gate+Up kernel operands"
)]
pub(crate) fn dispatch_moe_gu_m1<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    active_ids: u64,
    out_mid: u64,
    num_active: i32,
    inter: i32,
    hidden: i32,
    gate_cap: f32,
    up_cap: f32,
) -> L0Result<()> {
    match quant {
        ExpertQuant::W3A16G64 => xedeek_l0::MoeKernels::new(catalog).moe_w3a16_gate_up_swiglu(
            sink,
            &xedeek_l0::MoeW3a16GateUpArgs {
                x,
                experts_qw: qw,
                experts_sc: sc,
                active_expert_ids: active_ids,
                out_mid,
                num_active,
                inter,
                hidden,
                gate_cap,
                up_cap,
                split_k: 0,
            },
            None,
            &[],
        ),
        ExpertQuant::W4A16G128 => crate::kernels::moe_w4a16_gate_up_swiglu(
            catalog, sink, x, qw, sc, active_ids, out_mid, num_active, inter, hidden, gate_cap,
            up_cap, 0,
        ),
        ExpertQuant::W4A16G32Asym => xedeek_l0::MoeKernels::new(catalog)
            .moe_w4a16_g32_asym_gate_up_swiglu(
                sink,
                &xedeek_l0::MoeW4a16G32AsymGateUpArgs {
                    x,
                    experts_qw: qw,
                    experts_sm: sc,
                    active_expert_ids: active_ids,
                    out_mid,
                    num_active,
                    inter,
                    hidden,
                    gate_cap,
                    up_cap,
                    split_k: 0,
                },
                None,
                &[],
            ),
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog).moe_nvfp4_gate_up_swiglu(
            sink,
            &xedeek_l0::MoeNvfp4GateUpArgs {
                x,
                experts_qw: qw,
                experts_sc: sc,
                experts_global_scales: gs_addr,
                active_expert_ids: active_ids,
                out_mid,
                num_active,
                inter,
                hidden,
                gate_cap,
                up_cap,
                split_k: 0,
            },
            None,
            &[],
        ),
    }
}

/// Dispatches `M=1` MoE Down+Accum (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, or `Nvfp4G16`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat M=1 MoE Down+Accum kernel operands"
)]
pub(crate) fn dispatch_moe_dn_m1<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x_mid: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    active_ids: u64,
    active_wts: u64,
    y: u64,
    num_active: i32,
    hidden: i32,
    inter: i32,
    residual_add: Option<u64>,
    w4_split_k: i32,
) -> L0Result<()> {
    match quant {
        ExpertQuant::W3A16G64 => crate::kernels::moe_w3a16_down_accum(
            catalog,
            sink,
            x_mid,
            qw,
            sc,
            active_ids,
            active_wts,
            y,
            num_active,
            hidden,
            inter,
            residual_add,
            0,
        ),
        ExpertQuant::W4A16G128 => xedeek_l0::MoeKernels::new(catalog).moe_w4a16_down_accum(
            sink,
            &xedeek_l0::MoeW4a16DownAccumArgs {
                x_mid,
                experts_qw: qw,
                experts_sc: sc,
                active_expert_ids: active_ids,
                active_expert_weights: active_wts,
                y,
                num_active,
                hidden,
                inter,
                residual_add,
                split_k: w4_split_k,
            },
            None,
            &[],
        ),
        ExpertQuant::W4A16G32Asym => xedeek_l0::MoeKernels::new(catalog)
            .moe_w4a16_g32_asym_down_accum(
                sink,
                &xedeek_l0::MoeW4a16G32AsymDownAccumArgs {
                    x_mid,
                    experts_qw: qw,
                    experts_sm: sc,
                    active_expert_ids: active_ids,
                    active_expert_weights: active_wts,
                    y,
                    num_active,
                    hidden,
                    inter,
                    residual_add,
                    split_k: w4_split_k,
                },
                None,
                &[],
            ),
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog).moe_nvfp4_down_accum(
            sink,
            &xedeek_l0::MoeNvfp4DownAccumArgs {
                x_mid,
                experts_qw: qw,
                experts_sc: sc,
                experts_global_scales: gs_addr,
                active_expert_ids: active_ids,
                active_expert_weights: active_wts,
                y,
                num_active,
                hidden,
                inter,
                residual_add,
                split_k: 0,
            },
            None,
            &[],
        ),
    }
}

/// Dispatches grouped MoE Gate+Up+SwiGLU (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, or `Nvfp4G16`) with `group_stride = 8`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat grouped MoE Gate+Up+SwiGLU kernel operands"
)]
pub(crate) fn dispatch_moe_gu_grouped<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    slots: u64,
    cnt: u64,
    tids: u64,
    pids: u64,
    out_mid: u64,
    num_groups: i32,
    inter: i32,
    hidden: i32,
    gate_cap: f32,
    up_cap: f32,
) -> L0Result<()> {
    match quant {
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog)
            .moe_nvfp4_gate_up_swiglu_grouped(
                sink,
                &xedeek_l0::MoeNvfp4GateUpGroupedArgs {
                    x,
                    experts_qw: qw,
                    experts_sc: sc,
                    experts_global_scales: gs_addr,
                    groups: xedeek_l0::MoeGroupBufs {
                        slots,
                        tok_cnt: cnt,
                        tok_ids: tids,
                        pair_ids: pids,
                        tok_wts: 0,
                    },
                    out_mid,
                    num_groups,
                    group_stride: 8,
                    inter,
                    hidden,
                    gate_cap,
                    up_cap,
                },
                None,
                &[],
            ),
        ExpertQuant::W4A16G32Asym => xedeek_l0::MoeKernels::new(catalog)
            .moe_w4a16_g32_asym_gate_up_swiglu_grouped(
                sink,
                &xedeek_l0::MoeW4a16G32AsymGateUpGroupedArgs {
                    x,
                    experts_qw: qw,
                    experts_sm: sc,
                    groups: xedeek_l0::MoeGroupBufs {
                        slots,
                        tok_cnt: cnt,
                        tok_ids: tids,
                        pair_ids: pids,
                        tok_wts: 0,
                    },
                    out_mid,
                    num_groups,
                    group_stride: 8,
                    inter,
                    hidden,
                    gate_cap,
                    up_cap,
                },
                None,
                &[],
            ),
        ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128 => {
            crate::kernels::moe_gate_up_swiglu_grouped(
                catalog,
                sink,
                quant == ExpertQuant::W3A16G64,
                x,
                qw,
                sc,
                slots,
                cnt,
                tids,
                pids,
                out_mid,
                num_groups,
                inter,
                hidden,
                gate_cap,
                up_cap,
            )
        }
    }
}

/// Dispatches grouped MoE Down+Accum (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, or `Nvfp4G16`) with `group_stride = 8`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat grouped MoE Down+Accum kernel operands"
)]
pub(crate) fn dispatch_moe_dn_grouped<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x_mid: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    slots: u64,
    cnt: u64,
    pids: u64,
    wts: u64,
    hcnt: u64,
    hpids: u64,
    pair_out: u64,
    y: u64,
    m: i32,
    top_k: i32,
    num_groups: i32,
    hidden: i32,
    inter: i32,
    residual_add: Option<u64>,
) -> L0Result<()> {
    match quant {
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog)
            .moe_nvfp4_down_grouped_accum(
                sink,
                &xedeek_l0::MoeNvfp4DownGroupedStage1Args {
                    x_mid,
                    experts_qw: qw,
                    experts_sc: sc,
                    experts_global_scales: gs_addr,
                    groups: xedeek_l0::MoeGroupBufs {
                        slots,
                        tok_cnt: cnt,
                        tok_ids: 0,
                        pair_ids: pids,
                        tok_wts: wts,
                    },
                    pair_out_half: pair_out,
                    num_groups,
                    group_stride: 8,
                    hidden,
                    inter,
                },
                &xedeek_l0::MoeDownReduceArgs {
                    pair_out_half: pair_out,
                    tok_hot_cnt: hcnt,
                    tok_hot_pair_ids: hpids,
                    y,
                    m,
                    top_k,
                    hidden,
                    residual_add,
                },
                None,
                &[],
            ),
        ExpertQuant::W4A16G32Asym => xedeek_l0::MoeKernels::new(catalog)
            .moe_w4a16_g32_asym_down_grouped_accum(
                sink,
                &xedeek_l0::MoeW4a16G32AsymDownGroupedStage1Args {
                    x_mid,
                    experts_qw: qw,
                    experts_sm: sc,
                    groups: xedeek_l0::MoeGroupBufs {
                        slots,
                        tok_cnt: cnt,
                        tok_ids: 0,
                        pair_ids: pids,
                        tok_wts: wts,
                    },
                    pair_out_half: pair_out,
                    num_groups,
                    group_stride: 8,
                    hidden,
                    inter,
                },
                &xedeek_l0::MoeDownReduceArgs {
                    pair_out_half: pair_out,
                    tok_hot_cnt: hcnt,
                    tok_hot_pair_ids: hpids,
                    y,
                    m,
                    top_k,
                    hidden,
                    residual_add,
                },
                None,
                &[],
            ),
        ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128 => crate::kernels::moe_down_grouped_accum(
            catalog,
            sink,
            quant == ExpertQuant::W3A16G64,
            x_mid,
            qw,
            sc,
            slots,
            cnt,
            pids,
            wts,
            hcnt,
            hpids,
            pair_out,
            y,
            m,
            top_k,
            num_groups,
            hidden,
            inter,
            residual_add,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
    use xedeek_core::quant::q8::Q8G128Spec;
    use xedeek_core::quant::w4a16::W4A16G128Spec;
    use xedeek_core::quant::w4a16_g32_asym::W4A16G32AsymSpec;
    use xedeek_core::TensorDType;

    #[test]
    fn weight_quant_nvfp4_sizing_and_dtype_roundtrip() {
        let (n, k) = (4096usize, 2048usize);
        assert_eq!(
            WeightQuant::W4A16G32Asym.total_weight_bytes(n, k),
            W4A16G32AsymSpec::total_weight_bytes(n, k)
        );
        assert_eq!(
            ExpertQuant::W4A16G32Asym.total_weight_bytes(n, k),
            W4A16G32AsymSpec::total_weight_bytes(n, k)
        );
        assert_eq!(
            WeightQuant::from_tensor_dtype(TensorDType::W4A16G32Asym).unwrap(),
            WeightQuant::W4A16G32Asym
        );
        assert_eq!(
            ExpertQuant::from_tensor_dtype(TensorDType::W4A16G32Asym).unwrap(),
            ExpertQuant::W4A16G32Asym
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.qweight_bytes(n, k),
            Nvfp4G16Spec::qweight_u32_count(n, k) * 4
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.scale_bytes(n, k),
            Nvfp4G16Spec::scale_u8_count(n, k)
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.total_weight_bytes(n, k),
            Nvfp4G16Spec::total_weight_bytes(n, k)
        );
        assert_eq!(
            WeightQuant::W4A16G128.total_weight_bytes(n, k),
            W4A16G128Spec::total_weight_bytes(n, k)
        );
        assert_eq!(
            WeightQuant::Q8G128.total_weight_bytes(n, k),
            Q8G128Spec::total_weight_bytes(n, k)
        );

        assert_eq!(
            WeightQuant::from_tensor_dtype(TensorDType::Nvfp4G16).unwrap(),
            WeightQuant::Nvfp4G16
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.to_tensor_dtype(),
            TensorDType::Nvfp4G16
        );
        assert_eq!(
            WeightQuant::try_from(TensorDType::Nvfp4G16).unwrap(),
            WeightQuant::Nvfp4G16
        );
        assert_eq!(
            WeightQuant::from_tensor_dtype(TensorDType::F16)
                .unwrap()
                .total_weight_bytes(n, k),
            2 * n * k
        );
        assert!(WeightQuant::from_tensor_dtype(TensorDType::F32).is_err());
    }

    #[test]
    fn linear_weight_default_sets_unit_global_scale() {
        let lw = LinearWeight::default();
        assert_eq!(lw.quant, WeightQuant::W4A16G128);
        assert_eq!(lw.global_scale.to_bits(), 1.0f32.to_bits());
        assert_eq!(lw.w.addr, 0);
        assert_eq!(lw.s.addr, 0);
        assert_eq!(lw.out_features, 0);
        assert_eq!(lw.in_features, 0);
    }
}
