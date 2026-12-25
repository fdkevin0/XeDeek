//! Cross-quantization (`W4A16G128`, `W4A16G32Asym`, `Q8G128`, `NVFP4_G16`, `F16`) dense linear,
//! QKV, and Gate+Up+SiLU kernel dispatch helpers and [`LinearWeight`] arena upload.

pub use xedeek_core::WeightQuant;

use xedeek_hf::PackedLinear;
use xedeek_l0::{
    ComputeSink, DevBufMut, DevBufRef, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog,
    L0Error, L0Result, TypedQ8LinearArgs, TypedResidual, TypedW4a16LinearArgs,
};

use crate::causal_target::{
    nvfp4_qkv_part_byte_offsets, qkv_scales_equal, upload_bytes_arena, DenseNvfp4SeqBuf, DevSlice,
    UploadStagingRing,
};
pub(crate) use crate::causal_target::{LinearWeightData, LinearWeightRef};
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

impl<'a> LinearWeightRef<'a> {
    /// Borrows typed weight/scale views for `[out_features, in_features]` from `weight_arena`.
    pub fn from_slices(
        quant: WeightQuant,
        weight_arena: &'a DeviceArena,
        w: DevSlice,
        s: DevSlice,
        global_scale: f32,
        out_features: i32,
        in_features: i32,
    ) -> L0Result<Self> {
        if out_features <= 0 || in_features <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "LinearWeightRef invalid dims: n={out_features}, k={in_features}"
            )));
        }
        let (n, k) = (out_features as usize, in_features as usize);
        let data = match quant {
            WeightQuant::F16 => LinearWeightData::F16 {
                weight: w.as_typed_ref::<u16>(weight_arena, n * k)?,
            },
            WeightQuant::W4A16G128 => LinearWeightData::W4A16G128 {
                qweight: w.as_typed_ref::<u32>(weight_arena, n * (k / 8))?,
                scales: s.as_typed_ref::<u16>(weight_arena, n * (k / 128))?,
            },
            WeightQuant::W4A16G32Asym => LinearWeightData::W4A16G32Asym {
                qweight: w.as_typed_ref::<u8>(weight_arena, quant.qweight_bytes(n, k))?,
                scales: s.as_typed_ref::<u8>(weight_arena, quant.scale_bytes(n, k))?,
            },
            WeightQuant::Q8G128 => LinearWeightData::Q8G128 {
                qweight: w.as_typed_ref::<u32>(weight_arena, n * (k / 4))?,
                scales: s.as_typed_ref::<u16>(weight_arena, n * (k / 128))?,
            },
            WeightQuant::Nvfp4G16 => LinearWeightData::Nvfp4G16 {
                qweight: w.as_typed_ref::<u8>(weight_arena, quant.qweight_bytes(n, k))?,
                scales: s.as_typed_ref::<u8>(weight_arena, quant.scale_bytes(n, k))?,
                global_scale,
            },
        };
        Ok(Self {
            data,
            out_features,
            in_features,
        })
    }

    /// Borrows typed weight/scale views for `[out_features, in_features]` from standalone
    /// [`DeviceBuffer`]s (e.g. [`crate::lm_head::LmHeadDevice`]).
    pub fn from_device_buffers(
        quant: WeightQuant,
        w: &'a DeviceBuffer,
        s: Option<&'a DeviceBuffer>,
        global_scale: f32,
        out_features: i32,
        in_features: i32,
    ) -> L0Result<Self> {
        if out_features <= 0 || in_features <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "LinearWeightRef invalid dims: n={out_features}, k={in_features}"
            )));
        }
        let (n, k) = (out_features as usize, in_features as usize);
        let req_s = || {
            s.ok_or_else(|| {
                L0Error::InvalidArgument(format!("missing scale buffer for {quant:?} weight"))
            })
        };
        let data = match quant {
            WeightQuant::F16 => LinearWeightData::F16 {
                weight: w.typed_subslice_ref::<u16>(0, n * k)?,
            },
            WeightQuant::W4A16G128 => LinearWeightData::W4A16G128 {
                qweight: w.typed_subslice_ref::<u32>(0, n * (k / 8))?,
                scales: req_s()?.typed_subslice_ref::<u16>(0, n * (k / 128))?,
            },
            WeightQuant::W4A16G32Asym => LinearWeightData::W4A16G32Asym {
                qweight: w.typed_subslice_ref::<u8>(0, quant.qweight_bytes(n, k))?,
                scales: req_s()?.typed_subslice_ref::<u8>(0, quant.scale_bytes(n, k))?,
            },
            WeightQuant::Q8G128 => LinearWeightData::Q8G128 {
                qweight: w.typed_subslice_ref::<u32>(0, n * (k / 4))?,
                scales: req_s()?.typed_subslice_ref::<u16>(0, n * (k / 128))?,
            },
            WeightQuant::Nvfp4G16 => LinearWeightData::Nvfp4G16 {
                qweight: w.typed_subslice_ref::<u8>(0, quant.qweight_bytes(n, k))?,
                scales: req_s()?.typed_subslice_ref::<u8>(0, quant.scale_bytes(n, k))?,
                global_scale,
            },
        };
        Ok(Self {
            data,
            out_features,
            in_features,
        })
    }

    /// Quantization format of this weight view.
    #[inline]
    #[must_use]
    pub const fn quant(&self) -> WeightQuant {
        match self.data {
            LinearWeightData::F16 { .. } => WeightQuant::F16,
            LinearWeightData::W4A16G128 { .. } => WeightQuant::W4A16G128,
            LinearWeightData::W4A16G32Asym { .. } => WeightQuant::W4A16G32Asym,
            LinearWeightData::Q8G128 { .. } => WeightQuant::Q8G128,
            LinearWeightData::Nvfp4G16 { .. } => WeightQuant::Nvfp4G16,
        }
    }

    /// Raw weight device address for legacy kernels not yet migrated to typed buffer args.
    #[inline]
    #[must_use]
    pub const fn weight_addr(&self) -> u64 {
        match self.data {
            LinearWeightData::F16 { weight } => weight.device_addr(),
            LinearWeightData::W4A16G128 { qweight, .. }
            | LinearWeightData::Q8G128 { qweight, .. } => qweight.device_addr(),
            LinearWeightData::W4A16G32Asym { qweight, .. }
            | LinearWeightData::Nvfp4G16 { qweight, .. } => qweight.device_addr(),
        }
    }

    /// Raw scale device address (`0` for FP16) for legacy kernels not yet migrated to typed args.
    #[inline]
    #[must_use]
    pub const fn scale_addr(&self) -> u64 {
        match self.data {
            LinearWeightData::F16 { .. } => 0,
            LinearWeightData::W4A16G128 { scales, .. }
            | LinearWeightData::Q8G128 { scales, .. } => scales.device_addr(),
            LinearWeightData::W4A16G32Asym { scales, .. }
            | LinearWeightData::Nvfp4G16 { scales, .. } => scales.device_addr(),
        }
    }

    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T [+ residual]`.
    pub fn dispatch<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        x: DevBufRef<'_, u16>,
        out: DevBufMut<'_, u16>,
        residual: TypedResidual<'_>,
        m: i32,
    ) -> L0Result<()> {
        let (n, k) = (self.out_features, self.in_features);
        match self.data {
            LinearWeightData::W4A16G128 { qweight, scales } => {
                xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                    sink,
                    TypedW4a16LinearArgs {
                        x,
                        qweight,
                        scales,
                        y: out,
                        m,
                        n,
                        k,
                        residual,
                    },
                    None,
                    &[],
                )
            }
            LinearWeightData::Q8G128 { qweight, scales } => xedeek_l0::W4a16Kernels::new(catalog)
                .q8_g128_linear_f16(
                    sink,
                    TypedQ8LinearArgs {
                        x,
                        qweight,
                        scales,
                        out,
                        m,
                        out_features: n,
                        in_features: k,
                        bias: None,
                        residual,
                    },
                    None,
                    &[],
                ),
            LinearWeightData::F16 { weight } => {
                let res_addr = validate_linear_io(x, &out, residual, m, n, k)?;
                xedeek_l0::W4a16Kernels::new(catalog).f16_linear(
                    sink,
                    &xedeek_l0::F16LinearArgs {
                        x: x.device_addr(),
                        weight: weight.device_addr(),
                        out: out.device_addr(),
                        m,
                        n,
                        k,
                        epilogue: xedeek_l0::F16Epilogue::Linear { residual: res_addr },
                    },
                    None,
                    &[],
                )
            }
            LinearWeightData::W4A16G32Asym { qweight, scales } => {
                let res_addr = validate_linear_io(x, &out, residual, m, n, k)?;
                xedeek_l0::W4a16G32AsymKernels::new(catalog).w4a16_g32_asym_linear(
                    sink,
                    x.device_addr(),
                    qweight.device_addr(),
                    scales.device_addr(),
                    out.device_addr(),
                    m,
                    n,
                    k,
                    res_addr,
                    None,
                    &[],
                )
            }
            LinearWeightData::Nvfp4G16 {
                qweight,
                scales,
                global_scale,
            } => {
                let res_addr = validate_linear_io(x, &out, residual, m, n, k)?;
                xedeek_l0::Nvfp4Kernels::new(catalog).nvfp4_linear(
                    sink,
                    x.device_addr(),
                    qweight.device_addr(),
                    scales.device_addr(),
                    global_scale,
                    out.device_addr(),
                    m,
                    n,
                    k,
                    res_addr,
                    None,
                    &[],
                )
            }
        }
    }
}

fn validate_linear_io(
    x: DevBufRef<'_, u16>,
    out: &DevBufMut<'_, u16>,
    residual: TypedResidual<'_>,
    m: i32,
    n: i32,
    k: i32,
) -> L0Result<Option<u64>> {
    if m <= 0 || n <= 0 || k <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "linear dispatch invalid dims: m={m}, n={n}, k={k}"
        )));
    }
    let (need_x, need_y) = ((m as usize) * (k as usize), (m as usize) * (n as usize));
    if x.len() < need_x || out.len() < need_y {
        return Err(L0Error::InvalidArgument(format!(
            "linear dispatch buffer too small: x={} (need >={need_x}), out={} (need >={need_y})",
            x.len(),
            out.len()
        )));
    }
    match residual {
        TypedResidual::None => Ok(None),
        TypedResidual::InPlace => Ok(Some(out.device_addr())),
        TypedResidual::Separate(res) => {
            if res.len() < need_y {
                return Err(L0Error::InvalidArgument(format!(
                    "linear dispatch residual len {} < {need_y}",
                    res.len()
                )));
            }
            Ok(Some(res.device_addr()))
        }
    }
}

impl LinearWeight {
    /// Borrows this weight as a bounds-checked [`LinearWeightRef`] from `weight_arena`.
    pub(crate) fn borrow<'a>(
        &self,
        weight_arena: &'a DeviceArena,
    ) -> L0Result<LinearWeightRef<'a>> {
        LinearWeightRef::from_slices(
            self.quant,
            weight_arena,
            self.w,
            self.s,
            self.global_scale,
            self.out_features,
            self.in_features,
        )
    }

    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T` for workspace slices
    /// residing in `ws_arena`.
    pub fn linear_f16<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        weight_arena: &DeviceArena,
        ws_arena: &mut DeviceArena,
        io: (DevSlice, DevSlice),
        m: i32,
    ) -> L0Result<()> {
        self.linear_f16_residual(catalog, sink, weight_arena, ws_arena, (io.0, io.1, None), m)
    }

    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T [+ residual]` for workspace
    /// slices residing in `ws_arena`. When `residual == Some(r)` with `r.addr == out.addr`,
    /// dispatches with [`TypedResidual::InPlace`] without aliasing `out`.
    pub fn linear_f16_residual<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        weight_arena: &DeviceArena,
        ws_arena: &mut DeviceArena,
        (x, out, residual): (DevSlice, DevSlice, Option<DevSlice>),
        m: i32,
    ) -> L0Result<()> {
        if m <= 0 || self.out_features <= 0 || self.in_features <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "LinearWeight::linear_f16_residual invalid dims: m={m}, n={}, k={}",
                self.out_features, self.in_features
            )));
        }
        let (m_u, n_u, k_u) = (
            m as usize,
            self.out_features as usize,
            self.in_features as usize,
        );
        let mut scope = ws_arena.disjoint_scope();
        let x_buf = x.borrow_ref::<u16>(&mut scope, m_u * k_u)?;
        let out_buf = out.borrow_mut::<u16>(&mut scope, m_u * n_u)?;
        let res_mode = match residual {
            None => TypedResidual::None,
            Some(r) if r.addr == out.addr => TypedResidual::InPlace,
            Some(r) => TypedResidual::Separate(r.borrow_ref::<u16>(&mut scope, m_u * n_u)?),
        };
        self.borrow(weight_arena)?
            .dispatch(catalog, sink, x_buf, out_buf, res_mode, m)
    }

    /// Launches `Q8G128` linear projection with optional FP16 bias and optional in-place residual.
    pub(crate) fn linear_q8_bias_residual<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        weight_arena: &DeviceArena,
        ws_arena: &mut DeviceArena,
        (x, out, bias, in_place): (DevSlice, DevSlice, DevSlice, bool),
        m: i32,
    ) -> L0Result<()> {
        let LinearWeightData::Q8G128 { qweight, scales } = self.borrow(weight_arena)?.data else {
            return Err(L0Error::InvalidArgument(format!(
                "linear_q8_bias_residual requires Q8G128 (got {:?})",
                self.quant
            )));
        };
        let (m_u, n_u, k_u) = (
            m as usize,
            self.out_features as usize,
            self.in_features as usize,
        );
        let mut scope = ws_arena.disjoint_scope();
        let args = TypedQ8LinearArgs {
            x: x.borrow_ref::<u16>(&mut scope, m_u * k_u)?,
            qweight,
            scales,
            out: out.borrow_mut::<u16>(&mut scope, m_u * n_u)?,
            m,
            out_features: self.out_features,
            in_features: self.in_features,
            bias: (bias.addr != 0)
                .then(|| bias.as_typed_ref::<u16>(weight_arena, n_u))
                .transpose()?,
            residual: if in_place {
                TypedResidual::InPlace
            } else {
                TypedResidual::None
            },
        };
        xedeek_l0::W4a16Kernels::new(catalog).q8_g128_linear_f16(sink, args, None, &[])
    }
}

/// Dispatches fused `W4A16` split linear for GDN `in_proj_qkv` + optional `in_proj_z`,
/// falling back to separate typed linear launches for non-`W4A16` projections.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors fused GDN in_proj_qkv + in_proj_z kernel operands"
)]
pub(crate) fn dispatch_gdn_qkv_z<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    weight_arena: &DeviceArena,
    qkv: &LinearWeight,
    z: Option<&LinearWeight>,
    x: DevBufRef<'_, u16>,
    y_qkv: DevBufMut<'_, u16>,
    y_z: Option<DevBufMut<'_, u16>>,
    m: i32,
) -> L0Result<()> {
    let w4 = WeightQuant::W4A16G128;
    if qkv.quant == w4 && z.is_none_or(|zw| zw.quant == w4) {
        let (yz, n1) = match (z, y_z.as_ref()) {
            (Some(zw), Some(yb)) => (yb.device_addr(), zw.out_features),
            _ => (0, 0),
        };
        return xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear_split(
            sink,
            &xedeek_l0::W4a16LinearSplitArgs {
                x: x.device_addr(),
                qweight: qkv.w.addr,
                scales: qkv.s.addr,
                y0: y_qkv.device_addr(),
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
    qkv.borrow(weight_arena)?
        .dispatch(catalog, sink, x, y_qkv, TypedResidual::None, m)?;
    if let (Some(zw), Some(yz)) = (z, y_z) {
        zw.borrow(weight_arena)?
            .dispatch(catalog, sink, x, yz, TypedResidual::None, m)?;
    }
    Ok(())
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
pub(crate) fn dispatch_qkv_nvfp4_arena<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    arena: &mut DeviceArena,
    sink: &mut S,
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
            catalog, sink, x, qkv_w, qkv_s, qkv_gs, d_qkv.addr, m, q_dim, kv_dim, hidden,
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
            sink,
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
            sink.copy_d2d_arena(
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
            &xedeek_l0::MoeM1GateUpParams {
                x,
                experts_qw: gu_w,
                experts_sc: gu_s,
                experts_global_scales: gu_gs_pair,
                active_expert_ids: seq_buf.seq_addr(),
                out_mid,
                inter,
                ..Default::default()
            },
            (1, hidden),
            0,
            None,
            &[],
        );
    }
    let cnt_addr = seq_buf.count_addr(m as usize)?;
    nv.moe_nvfp4_gate_up_swiglu_grouped(
        sink,
        &xedeek_l0::MoeGroupedGateUpParams {
            x,
            experts_qw: gu_w,
            experts_sc: gu_s,
            experts_global_scales: gu_gs_pair,
            group_slots: seq_buf.seq_addr(),
            group_tok_cnt: cnt_addr,
            group_tok_ids: seq_buf.seq_addr(),
            group_pair_ids: seq_buf.seq_addr(),
            out_mid,
            num_groups: 1,
            group_stride: m,
            inter,
            hidden,
            ..Default::default()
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
                &xedeek_l0::Q8GateUpSiluParams {
                    x,
                    gate_qw: w,
                    gate_sc: s,
                    up_qw: w + quant.qweight_bytes(n, k) as u64,
                    up_sc: s + quant.scale_bytes(n, k) as u64,
                    out: out_mid,
                    m,
                    inter_features: inter,
                    in_features: hidden,
                    ..Default::default()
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
            xedeek_l0::W4a16Kernels::new(catalog)
                .fused_w4a16_gate_up_silu(sink, x, w, s, out_mid, m, inter, hidden)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal_target::ExpertQuant;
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
