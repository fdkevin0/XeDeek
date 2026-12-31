//! General single-matrix Dense CPU offload primitives (`linear`, `gate_up_swiglu`, `rms_norm`)
//! and unified storage-generic quantized containers (`QuantMatrix<S>`, `QuantGateUp<S>`).

use core::fmt;
use core::marker::PhantomData;

use xedeek_core::quant::mxfp8::Mxfp8G32Spec;
use xedeek_core::quant::nvfp4::fp8_e4m3fn_lut;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::ScaleKind;
use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::kernel_skeleton::{
    dispatch_fp4_tile, fp4_input_view, pack_fp4_input, run_dn_batch, run_gu_batch_slices, BatchX,
    DownAccum, Fp4TileW, Projection, TileDotKernel, TileRange, TileWeights, FP4_K_BLK, FP4_TILE_N,
    FP4_U32_PER_KBLK,
};
use crate::mxfp4_relu2::Mxfp4TileKernel;
use crate::nvfp4_avx512::Nvfp4TileKernel;
use crate::scratch::{ensure_zeroed, ScratchBuffers};
use crate::simd_util::{convert_f32_to_f16, prepare_x_f32, swiglu_softcap_f16_scalar};
use crate::types::{CpuIsa, MoeWeightFormat};

/// Backing buffer family for [`QuantMatrix`] and [`QuantGateUp`] ([`Owned`] vs [`Borrowed`]).
pub trait QuantStorage {
    /// Packed quantized weight word storage (`Vec<u32>` or `&[u32]`).
    type U32: AsRef<[u32]> + Clone + fmt::Debug;
    /// FP16 (`u16`) group scale storage (`Vec<u16>` or `&[u16]`).
    type U16: AsRef<[u16]> + Clone + fmt::Debug;
    /// 8-bit (`u8`) group scale storage (`Vec<u8>` or `&[u8]`).
    type U8: AsRef<[u8]> + Clone + fmt::Debug;
    /// FP32 (`f32`) per-channel scale storage (`Vec<f32>` or `&[f32]`).
    type F32: AsRef<[f32]> + Clone + fmt::Debug;
}

/// Owned host-RAM `Vec`-backed storage marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Owned;
impl QuantStorage for Owned {
    type U32 = Vec<u32>;
    type U16 = Vec<u16>;
    type U8 = Vec<u8>;
    type F32 = Vec<f32>;
}

/// Zero-copy borrowed slice storage marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Borrowed<'a>(PhantomData<&'a ()>);
impl<'a> QuantStorage for Borrowed<'a> {
    type U32 = &'a [u32];
    type U16 = &'a [u16];
    type U8 = &'a [u8];
    type F32 = &'a [f32];
}

/// Group or per-channel scale buffer typed by storage family (`F16`, `U8`, or `F32`).
#[derive(Debug, Clone)]
pub enum QuantScales<S: QuantStorage> {
    /// FP16 (`u16`) group scales (`W4A16_G128`, `W4A16_G32_ASYM`, `W3A16_G64`, `Q8_0_G128`).
    F16(S::U16),
    /// 8-bit (`u8`) group scales (`MXFP4_G32`, `NVFP4_G16`).
    U8(S::U8),
    /// FP32 (`f32`) per-channel scales (`FP8_E4M3`).
    F32(S::F32),
}
impl Copy for QuantScales<Borrowed<'_>> {}

impl<S: QuantStorage> QuantScales<S> {
    /// Borrows this scale buffer as a zero-copy [`QuantScales<Borrowed<'_>>`].
    #[must_use]
    pub fn as_borrowed(&self) -> QuantScales<Borrowed<'_>> {
        match self {
            Self::F16(sc) => QuantScales::F16(sc.as_ref()),
            Self::U8(sc) => QuantScales::U8(sc.as_ref()),
            Self::F32(sc) => QuantScales::F32(sc.as_ref()),
        }
    }
    /// Total scale payload size in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::F16(sc) => core::mem::size_of_val(sc.as_ref()),
            Self::U8(sc) => sc.as_ref().len(),
            Self::F32(sc) => core::mem::size_of_val(sc.as_ref()),
        }
    }
}

macro_rules! impl_quant_container_common {
    ($($ty:ident),+) => {$(
        impl Copy for $ty<Borrowed<'_>> {}
        impl<S: QuantStorage> $ty<S> {
            /// Human-readable quantization format name (e.g. `"W4A16_G128"`).
            #[must_use]
            pub const fn format_name(&self) -> &'static str { self.fmt.spec().format_name }
            /// Total weight + scale payload bytes.
            #[must_use]
            pub fn byte_len(&self) -> usize {
                core::mem::size_of_val(self.qweight.as_ref()) + self.scales.byte_len()
            }
        }
    )+};
}

/// Storage-generic quantized Dense weight matrix `[out_features, in_features]` in canonical layout.
#[derive(Debug, Clone)]
pub struct QuantMatrix<S: QuantStorage> {
    /// Quantization format.
    pub fmt: MoeWeightFormat,
    /// Packed quantized weight words.
    pub qweight: S::U32,
    /// Group scale buffer matching `fmt.spec().scale_kind`.
    pub scales: QuantScales<S>,
    /// Per-tensor FP32 global scale (used by `NVFP4_G16`; `1.0` otherwise).
    pub global_scale: f32,
}

/// Storage-generic tile-interleaved `[2 * inter, hidden]` quantized Dense `gate_up` matrix.
#[derive(Debug, Clone)]
pub struct QuantGateUp<S: QuantStorage> {
    /// Quantization format.
    pub fmt: MoeWeightFormat,
    /// Tile-interleaved `[2 * inter, hidden]` quantized weight words.
    pub qweight: S::U32,
    /// Tile-interleaved `[2 * inter, hidden]` group scales.
    pub scales: QuantScales<S>,
    /// Per-tensor FP32 global scale for `gate` tiles (`1.0` unless `NVFP4_G16`).
    pub gate_s2: f32,
    /// Per-tensor FP32 global scale for `up` tiles (`1.0` unless `NVFP4_G16`).
    pub up_s2: f32,
}

impl_quant_container_common!(QuantMatrix, QuantGateUp);

impl<S: QuantStorage> QuantMatrix<S> {
    /// Constructs a quantized matrix container.
    #[must_use]
    pub const fn new(
        fmt: MoeWeightFormat,
        qweight: S::U32,
        scales: QuantScales<S>,
        global_scale: f32,
    ) -> Self {
        Self {
            fmt,
            qweight,
            scales,
            global_scale,
        }
    }
    /// Zero-copy borrowed view of this matrix.
    #[must_use]
    pub fn as_borrowed(&self) -> QuantMatrix<Borrowed<'_>> {
        let (qw, sc) = (self.qweight.as_ref(), self.scales.as_borrowed());
        QuantMatrix::new(self.fmt, qw, sc, self.global_scale)
    }
    /// Validates matrix shape `(n, k)`, scale kind, finiteness, and buffer lengths.
    pub fn validate(&self, n: usize, k: usize) -> Result<(), CpuMoeError> {
        let check = |what, expected, actual| {
            (actual >= expected)
                .then_some(())
                .ok_or(CpuMoeError::BufferLengthMismatch {
                    what,
                    expected,
                    actual,
                })
        };
        let spec = self.fmt.spec();
        if spec.has_global_scale && !self.global_scale.is_finite() {
            return Err(CpuMoeError::InvalidArgument(
                "NVFP4 global_scale must be finite",
            ));
        }
        spec.validate_shape(n, k)?;
        check(
            "qweight",
            spec.qweight_u32_count(n, k),
            self.qweight.as_ref().len(),
        )?;
        match (spec.scale_kind, &self.scales) {
            (ScaleKind::F16, QuantScales::F16(s)) => {
                check("scales", spec.scale_f16_count(n, k), s.as_ref().len())
            }
            (ScaleKind::U8, QuantScales::U8(s)) => {
                check("scales", spec.scale_u8_count(n, k), s.as_ref().len())
            }
            (ScaleKind::F32PerChannel, QuantScales::F32(s)) => {
                check("scales", spec.scale_f32_count(n, k), s.as_ref().len())
            }
            _ => Err(CpuMoeError::InvalidArgument(
                "scale buffer type mismatches quantization format",
            )),
        }
    }
}

impl<S: QuantStorage> QuantGateUp<S> {
    /// Constructs a tile-interleaved `gate_up` container.
    #[must_use]
    pub const fn new(
        fmt: MoeWeightFormat,
        qweight: S::U32,
        scales: QuantScales<S>,
        gate_s2: f32,
        up_s2: f32,
    ) -> Self {
        Self {
            fmt,
            qweight,
            scales,
            gate_s2,
            up_s2,
        }
    }
    /// Zero-copy borrowed view of this `gate_up` matrix.
    #[must_use]
    pub fn as_borrowed(&self) -> QuantGateUp<Borrowed<'_>> {
        let (qw, sc) = (self.qweight.as_ref(), self.scales.as_borrowed());
        QuantGateUp::new(self.fmt, qw, sc, self.gate_s2, self.up_s2)
    }
    /// Reinterprets this tile-interleaved `gate_up` matrix as a `[2 * inter, hidden]` [`QuantMatrix`] view.
    #[must_use]
    pub fn as_matrix(&self, global_scale: f32) -> QuantMatrix<Borrowed<'_>> {
        QuantMatrix::new(
            self.fmt,
            self.qweight.as_ref(),
            self.scales.as_borrowed(),
            global_scale,
        )
    }
    /// Validates `inter` divisibility, `2 * inter` shape, global scale finiteness, and buffer lengths.
    pub fn validate(&self, inter: usize, hidden: usize) -> Result<(), CpuMoeError> {
        let spec = self.fmt.spec();
        if spec.has_global_scale && (!self.gate_s2.is_finite() || !self.up_s2.is_finite()) {
            return Err(CpuMoeError::InvalidArgument(
                "NVFP4 gate/up global scales must be finite",
            ));
        }
        if inter == 0 || !inter.is_multiple_of(spec.tile_n) {
            return Err(CpuMoeError::InvalidShape(
                "gate_up inter must be > 0 and a multiple of tile_n",
            ));
        }
        let two_inter = inter
            .checked_mul(2)
            .ok_or(CpuMoeError::InvalidArgument("2 * inter overflow"))?;
        self.as_matrix(1.0).validate(two_inter, hidden)
    }
}

fn check_dense_io(
    x_len: usize,
    y_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(usize, usize), CpuMoeError> {
    let x_req = m
        .checked_mul(k)
        .ok_or(CpuMoeError::InvalidArgument("m * k overflow"))?;
    let y_req = m
        .checked_mul(n)
        .ok_or(CpuMoeError::InvalidArgument("m * n overflow"))?;
    for (what, expected, actual) in [("x_f16", x_req, x_len), ("y_out", y_req, y_len)] {
        if actual < expected {
            return Err(CpuMoeError::BufferLengthMismatch {
                what,
                expected,
                actual,
            });
        }
    }
    Ok((x_req, y_req))
}

fn prepare_u16_x<'a>(
    sc: &'a mut ScratchBuffers,
    isa: CpuIsa,
    fmt: MoeWeightFormat,
    x_f16: &[u16],
    m: usize,
    k: usize,
) -> (&'a [f32], &'a [f32], usize, Projection) {
    let xg = k / fmt.group_size();
    ensure_zeroed(&mut sc.x_f32, m * k);
    ensure_zeroed(&mut sc.x_bias, m * xg);
    for t in 0..m {
        let (xr, xbr) = (
            &mut sc.x_f32[t * k..(t + 1) * k],
            &mut sc.x_bias[t * xg..(t + 1) * xg],
        );
        prepare_x_f32(isa, fmt, &x_f16[t * k..(t + 1) * k], xr, xbr, k);
    }
    let proj = if m > 1 {
        Projection::Prefill(fmt)
    } else {
        Projection::Decode(fmt)
    };
    (&sc.x_f32[..m * k], &sc.x_bias[..m * xg], xg, proj)
}

fn eval_u16_linear_f32(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    (fmt, qw, sc_w): (MoeWeightFormat, &[u32], &[u16]),
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out: &mut [f32],
) {
    let (xf, xb, xg, proj) = prepare_u16_x(sc, isa, fmt, x_f16, m, k);
    let (tiles, qs, ss) = (
        n / 16,
        fmt.qweight_tile_u32_stride(k),
        fmt.scale_tile_f16_stride(k),
    );
    let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());
    pool.run(|tid, nt| {
        let (tb, te) = ((tiles * tid) / nt, (tiles * (tid + 1)) / nt);
        if tb >= te {
            return;
        }
        let (tn, cols) = (te - tb, (te - tb) * 16);
        let mut local_y = vec![0.0f32; m * cols];
        let (mut xr, mut xbr, mut toks, wts) =
            ([&[][..]; 8], [&[][..]; 8], [0usize; 8], [1.0f32; 8]);
        let mut base = 0usize;
        while base < m {
            let bn = 8.min(m - base);
            for j in 0..bn {
                let tok = base + j;
                (xr[j], xbr[j], toks[j]) = (
                    &xf[tok * k..(tok + 1) * k],
                    &xb[tok * xg..(tok + 1) * xg],
                    tok,
                );
            }
            let bx = BatchX {
                rows: &xr[..bn],
                bias: &xbr[..bn],
            };
            let tw = TileWeights {
                qw: &qw[tb * qs..],
                sc: &sc_w[tb * ss..],
            };
            let dn = DownAccum {
                token_indices: &toks[..bn],
                route_weights: &wts[..bn],
                y: &mut local_y,
                hidden: cols,
                acc: false,
            };
            run_dn_batch(
                isa,
                proj,
                bx,
                tw,
                dn,
                TileRange {
                    begin: 0,
                    end: tn,
                    k,
                },
            );
            base += bn;
        }
        for t in 0..m {
            let src = &local_y[t * cols..(t + 1) * cols];
            // SAFETY: `[t * n + tb * 16 .. +cols]` is strictly disjoint across `tid`s.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), y_ptr.ptr().add(t * n + tb * 16), cols);
            }
        }
    });
}

fn eval_fp4_linear_f32<K: TileDotKernel>(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    (qw, sc_b, gs): (&[u32], &[u8], f32),
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out: &mut [f32],
) {
    let isa = isa.clamp_to_supported();
    pack_fp4_input(sc, isa, x_f16, m * k);
    let inp = fp4_input_view(sc, isa, m * k);
    let (nk, tiles) = (k / FP4_K_BLK, n / FP4_TILE_N);
    let (qs, ss) = (nk * FP4_U32_PER_KBLK, nk * K::SC_PER_KBLK);
    let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());
    pool.run(|tid, nt| {
        let (tb, te) = ((tiles * tid) / nt, (tiles * (tid + 1)) / nt);
        let mut out_rows = [[0.0f32; 16]; 4];
        for tile in tb..te {
            let tw = Fp4TileW {
                qw: &qw[tile * qs..(tile + 1) * qs],
                sc: &sc_b[tile * ss..(tile + 1) * ss],
                gs,
                nk,
            };
            let mut row = 0usize;
            while row < m {
                let cnt = 4.min(m - row);
                let offs: [usize; 4] = std::array::from_fn(|j| (row + j) * k);
                dispatch_fp4_tile::<K>(isa, inp, &offs[..cnt], tw, &mut out_rows[..cnt]);
                for (j, vals) in out_rows.iter().enumerate().take(cnt) {
                    // SAFETY: `tile` owns strictly disjoint 16-float column slices per worker `tid`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            vals.as_ptr(),
                            y_ptr.ptr().add((row + j) * n + tile * 16),
                            16,
                        );
                    }
                }
                row += cnt;
            }
        }
    });
}

fn eval_fp8_e4m3_linear_f32(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    (qw, scales): (&[u32], &[f32]),
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out: &mut [f32],
) {
    ensure_zeroed(&mut sc.x_f32, m * k);
    for (dst, &bits) in sc.x_f32[..m * k].iter_mut().zip(&x_f16[..m * k]) {
        *dst = f16_bits_to_f32(bits);
    }
    let x_f32 = &sc.x_f32[..m * k];
    let lut = fp8_e4m3fn_lut();
    let (num_kg, tiles) = (k / Mxfp8G32Spec::GROUP_SIZE, n / Mxfp8G32Spec::TILE_N);
    let tile_u32 = num_kg * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());
    pool.run(|tid, nt| {
        let (tb, te) = ((tiles * tid) / nt, (tiles * (tid + 1)) / nt);
        for tile in tb..te {
            let w_tile = &qw[tile * tile_u32..(tile + 1) * tile_u32];
            let s_tile = &scales[tile * 16..(tile + 1) * 16];
            for row in 0..m {
                let xr = &x_f32[row * k..(row + 1) * k];
                let mut acc = [0.0f32; 16];
                for kg in 0..num_kg {
                    let kg_w = &w_tile[kg * Mxfp8G32Spec::U32_PER_TILE_GROUP..];
                    let kg_x = &xr[kg * Mxfp8G32Spec::GROUP_SIZE..];
                    for sub in 0..Mxfp8G32Spec::SUBS_PER_GROUP {
                        let sub_w = &kg_w[sub * 16..(sub + 1) * 16];
                        let (x0, x1, x2, x3) = (
                            kg_x[sub * 4],
                            kg_x[sub * 4 + 1],
                            kg_x[sub * 4 + 2],
                            kg_x[sub * 4 + 3],
                        );
                        for lane in 0..16 {
                            let b = sub_w[lane].to_le_bytes();
                            acc[lane] += lut[usize::from(b[0])] * x0
                                + lut[usize::from(b[1])] * x1
                                + lut[usize::from(b[2])] * x2
                                + lut[usize::from(b[3])] * x3;
                        }
                    }
                }
                for lane in 0..16 {
                    acc[lane] *= s_tile[lane];
                }
                // SAFETY: `tile` owns strictly disjoint 16-float column slices per worker `tid`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        acc.as_ptr(),
                        y_ptr.ptr().add(row * n + tile * 16),
                        16,
                    );
                }
            }
        }
    });
}

/// Executes a single-matrix quantized Dense linear projection `Y_f32[m, n] = X_f16[m, k] * W^T`.
pub(crate) fn eval_dense_linear_f32_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    w: QuantMatrix<Borrowed<'_>>,
    x: &[u16],
    dims: (usize, usize, usize),
    y: &mut [f32],
) -> Result<(), CpuMoeError> {
    let (m, n, k) = dims;
    w.validate(n, k)?;
    check_dense_io(x.len(), y.len(), m, n, k)?;
    if m == 0 {
        return Ok(());
    }
    let _guard = InferenceActiveGuard::acquire();
    match (w.fmt, w.scales) {
        (fmt, QuantScales::F16(s)) => {
            eval_u16_linear_f32(pool, sc, isa, (fmt, w.qweight, s), x, dims, y);
        }
        (MoeWeightFormat::Mxfp4G32, QuantScales::U8(s)) => {
            eval_fp4_linear_f32::<Mxfp4TileKernel>(pool, sc, isa, (w.qweight, s, 1.0), x, dims, y);
        }
        (MoeWeightFormat::Nvfp4G16, QuantScales::U8(s)) => {
            eval_fp4_linear_f32::<Nvfp4TileKernel>(
                pool,
                sc,
                isa,
                (w.qweight, s, w.global_scale),
                x,
                dims,
                y,
            );
        }
        (MoeWeightFormat::Fp8E4M3, QuantScales::F32(s)) => {
            eval_fp8_e4m3_linear_f32(pool, sc, (w.qweight, s), x, dims, y);
        }
        _ => unreachable!("QuantMatrix::validate ensures scale kind matches format"),
    }
    Ok(())
}

fn eval_f16_via_f32(
    x_len: usize,
    y_f16: &mut [u16],
    (m, n, k): (usize, usize, usize),
    run: impl FnOnce(&mut [f32]) -> Result<(), CpuMoeError>,
) -> Result<(), CpuMoeError> {
    let (_, y_req) = check_dense_io(x_len, y_f16.len(), m, n, k)?;
    let mut y_f32 = vec![0.0f32; y_req];
    run(&mut y_f32)?;
    if m > 0 {
        convert_f32_to_f16(&y_f32, &mut y_f16[..y_req]);
    }
    Ok(())
}

/// Executes a single-matrix quantized Dense linear projection into IEEE-754 FP16 bits.
pub(crate) fn eval_dense_linear_f16_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    w: QuantMatrix<Borrowed<'_>>,
    x: &[u16],
    dims: (usize, usize, usize),
    y: &mut [u16],
) -> Result<(), CpuMoeError> {
    eval_f16_via_f32(x.len(), y, dims, |yf| {
        eval_dense_linear_f32_core(pool, sc, isa, w, x, dims, yf)
    })
}

fn eval_u16_gate_up_swiglu_f32(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    (fmt, qw, scales): (MoeWeightFormat, &[u32], &[u16]),
    x_f16: &[u16],
    (m, inter, hidden, gc, uc): (usize, usize, usize, f32, f32),
    y_out: &mut [f32],
) {
    if gc > 0.0 || uc > 0.0 {
        let mut gu = vec![0.0f32; m * 2 * inter];
        eval_u16_linear_f32(
            pool,
            sc,
            isa,
            (fmt, qw, scales),
            x_f16,
            (m, 2 * inter, hidden),
            &mut gu,
        );
        apply_interleaved_swiglu(&gu, y_out, m, inter, (1.0, 1.0), (gc, uc));
        return;
    }
    let _guard = InferenceActiveGuard::acquire();
    let (xf, xb, xg, proj) = prepare_u16_x(sc, isa, fmt, x_f16, m, hidden);
    let (tiles, qs, ss) = (
        inter / 16,
        fmt.qweight_tile_u32_stride(hidden),
        fmt.scale_tile_f16_stride(hidden),
    );
    let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());
    pool.run(|tid, nt| {
        let (tb, te) = ((tiles * tid) / nt, (tiles * (tid + 1)) / nt);
        if tb >= te {
            return;
        }
        let (tn, off, len) = (te - tb, tb * 16, (te - tb) * 16);
        let (mut xr, mut xbr, mut base) = ([&[][..]; 8], [&[][..]; 8], 0usize);
        while base < m {
            let bn = 8.min(m - base);
            let mut out_slices: [&mut [f32]; 8] = Default::default();
            for j in 0..bn {
                let tok = base + j;
                (xr[j], xbr[j]) = (
                    &xf[tok * hidden..(tok + 1) * hidden],
                    &xb[tok * xg..(tok + 1) * xg],
                );
                // SAFETY: `(tok, tb..te)` owns strictly disjoint `len` floats in `y_out`.
                out_slices[j] = unsafe {
                    std::slice::from_raw_parts_mut(y_ptr.ptr().add(tok * inter + off), len)
                };
            }
            let bx = BatchX {
                rows: &xr[..bn],
                bias: &xbr[..bn],
            };
            let tw = TileWeights {
                qw: &qw[2 * tb * qs..],
                sc: &scales[2 * tb * ss..],
            };
            run_gu_batch_slices(
                isa,
                proj,
                bx,
                tw,
                &mut out_slices[..bn],
                TileRange {
                    begin: 0,
                    end: tn,
                    k: hidden,
                },
            );
            base += bn;
        }
    });
}

/// Executes a fused Dense tile-interleaved `gate_up` + (optional softcap) SwiGLU projection.
pub(crate) fn eval_dense_gate_up_swiglu_f32_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    w: QuantGateUp<Borrowed<'_>>,
    x_f16: &[u16],
    args: (usize, usize, usize, f32, f32),
    y_out: &mut [f32],
) -> Result<(), CpuMoeError> {
    let (m, inter, hidden, gc, uc) = args;
    if !gc.is_finite() || !uc.is_finite() {
        return Err(CpuMoeError::InvalidArgument(
            "SwiGLU softcap bounds must be finite",
        ));
    }
    w.validate(inter, hidden)?;
    check_dense_io(x_f16.len(), y_out.len(), m, inter, hidden)?;
    if m == 0 {
        return Ok(());
    }
    match w.scales {
        QuantScales::F16(s) => {
            eval_u16_gate_up_swiglu_f32(pool, sc, isa, (w.fmt, w.qweight, s), x_f16, args, y_out);
        }
        QuantScales::U8(_) | QuantScales::F32(_) => {
            let mut gu = vec![0.0f32; m * 2 * inter];
            eval_dense_linear_f32_core(
                pool,
                sc,
                isa,
                w.as_matrix(1.0),
                x_f16,
                (m, 2 * inter, hidden),
                &mut gu,
            )?;
            let gs = if w.fmt.spec().has_global_scale {
                (w.gate_s2, w.up_s2)
            } else {
                (1.0, 1.0)
            };
            apply_interleaved_swiglu(&gu, y_out, m, inter, gs, (gc, uc));
        }
    }
    Ok(())
}

fn apply_interleaved_swiglu(
    gu: &[f32],
    y_out: &mut [f32],
    m: usize,
    inter: usize,
    (gs, us): (f32, f32),
    (gc, uc): (f32, f32),
) {
    for row in 0..m {
        let (src, dst) = (
            &gu[row * 2 * inter..(row + 1) * 2 * inter],
            &mut y_out[row * inter..(row + 1) * inter],
        );
        for t in 0..(inter / 16) {
            for r in 0..16 {
                let (g, u) = (src[(2 * t) * 16 + r] * gs, src[(2 * t + 1) * 16 + r] * us);
                dst[t * 16 + r] = swiglu_softcap_f16_scalar(g, u, gc, uc);
            }
        }
    }
}

/// Executes a fused Dense `gate_up_swiglu` projection into IEEE-754 FP16 bits.
pub(crate) fn eval_dense_gate_up_swiglu_f16_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    w: QuantGateUp<Borrowed<'_>>,
    x_f16: &[u16],
    args: (usize, usize, usize, f32, f32),
    y_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    eval_f16_via_f32(x_f16.len(), y_f16, (args.0, args.1, args.2), |y| {
        eval_dense_gate_up_swiglu_f32_core(pool, sc, isa, w, x_f16, args, y)
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256_rmsnorm(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32,
        _mm_movehdup_ps, _mm_movehl_ps,
    };
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s2 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_rmsnorm_simd {
    ($($feat:literal, $w:literal, $fn_name:ident, $reduce:path => ($z:ident, $ld:ident, $st:ident, $set1:ident, $add:ident, $mul:ident, $fma:ident);)+) => {$(
        #[target_feature(enable = $feat)]
        unsafe fn $fn_name(x: &[f32], w: &[f32], eps: f32, off: f32, out: &mut [f32]) {
            use core::arch::x86_64::{$add, $fma, $ld, $mul, $set1, $st, $z};
            let (n, xp, mut a0, mut a1, mut i) = (x.len(), x.as_ptr(), $z(), $z(), 0usize);
            while i + 2 * $w <= n {
                let (v0, v1) = ($ld(xp.add(i)), $ld(xp.add(i + $w)));
                (a0, a1, i) = ($fma(v0, v0, a0), $fma(v1, v1, a1), i + 2 * $w);
            }
            while i + $w <= n {
                let v = $ld(xp.add(i));
                (a0, i) = ($fma(v, v, a0), i + $w);
            }
            let mut sum = $reduce($add(a0, a1));
            while i < n {
                let v = *xp.add(i);
                (sum, i) = (sum + v * v, i + 1);
            }
            let (rsqrt, mut j) = (1.0f32 / (sum / (n as f32) + eps).sqrt(), 0usize);
            let (rv, ov) = ($set1(rsqrt), $set1(off));
            while j + $w <= n {
                let xv = $ld(xp.add(j));
                let wv = $add($ld(w.as_ptr().add(j)), ov);
                $st(out.as_mut_ptr().add(j), $mul($mul(xv, rv), wv));
                j += $w;
            }
            while j < n {
                out[j] = x[j] * rsqrt * (w[j] + off);
                j += 1;
            }
        }
    )+};
}

#[cfg(target_arch = "x86_64")]
define_rmsnorm_simd! {
    "avx512f,fma", 16, rms_norm_avx512, core::arch::x86_64::_mm512_reduce_add_ps => (_mm512_setzero_ps, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps, _mm512_add_ps, _mm512_mul_ps, _mm512_fmadd_ps);
    "avx2,fma", 8, rms_norm_avx2, hsum_m256_rmsnorm => (_mm256_setzero_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, _mm256_add_ps, _mm256_mul_ps, _mm256_fmadd_ps);
}

/// Computes single-vector FP32 RMSNorm `out[i] = x[i] / sqrt(mean(x^2) + eps) * (weight[i] + weight_offset)`.
pub fn rms_norm_f32(
    isa: CpuIsa,
    x: &[f32],
    weight: &[f32],
    eps: f32,
    weight_offset: f32,
    out: &mut [f32],
) -> Result<(), CpuMoeError> {
    if x.is_empty() {
        return Err(CpuMoeError::InvalidShape(
            "rms_norm requires non-empty input",
        ));
    }
    if !eps.is_finite() || eps < 0.0 || !weight_offset.is_finite() {
        return Err(CpuMoeError::InvalidArgument(
            "rms_norm requires finite eps >= 0 and weight_offset",
        ));
    }
    let n = x.len();
    for (what, actual) in [("weight", weight.len()), ("out", out.len())] {
        if actual < n {
            return Err(CpuMoeError::BufferLengthMismatch {
                what,
                expected: n,
                actual,
            });
        }
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa != CpuIsa::Scalar {
        // SAFETY: `clamp_to_supported()` verified the target SIMD ISA; slice lengths validated above.
        unsafe {
            if isa == CpuIsa::Avx2 {
                rms_norm_avx2(x, &weight[..n], eps, weight_offset, &mut out[..n]);
            } else {
                rms_norm_avx512(x, &weight[..n], eps, weight_offset, &mut out[..n]);
            }
        }
        return Ok(());
    }
    let _ = isa;
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rsqrt = (1.0f64 / (sum_sq / (n as f64) + f64::from(eps)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * rsqrt * (weight[i] + weight_offset);
    }
    Ok(())
}

/// Computes batched FP16 RMSNorm across `m` rows of width `hidden` into IEEE-754 FP16 bits.
#[expect(
    clippy::too_many_arguments,
    reason = "public zero-allocation batched FP16 RMSNorm slice ABI"
)]
pub fn rms_norm_rows_f16(
    isa: CpuIsa,
    x_f16: &[u16],
    weight_f32: &[f32],
    m: usize,
    hidden: usize,
    eps: f32,
    weight_offset: f32,
    out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    if hidden == 0 {
        return Err(CpuMoeError::InvalidShape("rms_norm hidden must be > 0"));
    }
    if weight_f32.len() < hidden {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "weight_f32",
            expected: hidden,
            actual: weight_f32.len(),
        });
    }
    check_dense_io(x_f16.len(), out_f16.len(), m, hidden, hidden)?;
    if m == 0 {
        return Ok(());
    }
    let (mut row_in, mut row_out) = (vec![0.0f32; hidden], vec![0.0f32; hidden]);
    for t in 0..m {
        let r = t * hidden..(t + 1) * hidden;
        for (d, &b) in row_in.iter_mut().zip(&x_f16[r.clone()]) {
            *d = f16_bits_to_f32(b);
        }
        rms_norm_f32(
            isa,
            &row_in,
            &weight_f32[..hidden],
            eps,
            weight_offset,
            &mut row_out,
        )?;
        for (d, &v) in out_f16[r].iter_mut().zip(&row_out) {
            *d = f32_to_f16_bits(v);
        }
    }
    Ok(())
}
