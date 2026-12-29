//! General single-matrix Dense CPU offload primitives (`linear`, `gate_up_swiglu`, `rms_norm`).
//!
//! Decoupled from routed MoE wrappers in [`crate::grouped`], directly reusing the underlying
//! quantized tile micro-kernels (`W4A16_G128`, `W4A16_G32_ASYM`, `W3A16_G64`, `Q8_0_G128`,
//! `MXFP4_G32`, `NVFP4_G16`) across `SpinPool` with zero kernel duplication.

use xedeek_core::quant::mxfp4::{validate_mxfp4_shape, Mxfp4G32Spec};
use xedeek_core::quant::nvfp4::{validate_nvfp4_shape, Nvfp4G16Spec};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::kernel_skeleton::{
    run_dn_batch, run_gu_batch_slices, BatchX, DownAccum, Projection, TileRange, TileWeights,
};
use crate::mxfp4_relu2::{dispatch_mxfp4_tile, Mxfp4TileInput};
use crate::nvfp4_avx512::{dispatch_nvfp4_tile, Nvfp4TileInput};
use crate::scratch::{ensure_zeroed, ScratchBuffers};
use crate::simd_util::{convert_f32_to_f16, prepare_x_f32, swiglu_f16_round_scalar};
#[cfg(target_arch = "x86_64")]
use crate::simd_util::{pack_bf16_pairs_from_f16_avx512bf16, BF16_PERM_STRIDE4};
use crate::types::{CpuMoeIsa, MoeWeightFormat};

/// Non-owning view of a single quantized Dense weight matrix `[out_features, in_features]`
/// in canonical XeDeek GPU-matching tiled layout.
#[derive(Debug, Clone, Copy)]
pub enum DenseMatrixView<'a> {
    /// Symmetric 4-bit group-128 tiled layout (`W4A16_G128`).
    W4A16G128 {
        /// Packed 4-bit weight words (`[out_features, in_features / 8]`).
        qweight: &'a [u32],
        /// FP16 group scales (`[out_features, in_features / 128]`).
        scales: &'a [u16],
    },
    /// Asymmetric 4-bit group-32 tiled layout (`W4A16_G32_ASYM`).
    W4A16G32Asym {
        /// Packed 4-bit weight words.
        qweight: &'a [u32],
        /// Interleaved FP16 `(scale, min)` metadata.
        scales: &'a [u16],
    },
    /// 3-bit 2+1 split-plane group-64 tiled layout (`W3A16_G64`).
    W3A16G64 {
        /// Packed 3-bit split-plane words.
        qweight: &'a [u32],
        /// FP16 group scales.
        scales: &'a [u16],
    },
    /// Symmetric 8-bit group-128 tiled layout (`Q8_0_G128`).
    Q8G128 {
        /// Packed 8-bit signed weight words (`[out_features, in_features / 4]`).
        qweight: &'a [u32],
        /// FP16 group scales (`[out_features, in_features / 128]`).
        scales: &'a [u16],
    },
    /// OCP MX FP4 E2M1 + per-32 UE8M0 tiled layout (`MXFP4_G32`).
    Mxfp4G32 {
        /// Packed 4-bit E2M1 weight words.
        qweight: &'a [u32],
        /// Per-32 `UE8M0` scale bytes.
        scales: &'a [u8],
    },
    /// NVIDIA FP4 E2M1 + per-16 OCP FP8 E4M3FN + FP32 global scale tiled layout (`NVFP4_G16`).
    Nvfp4G16 {
        /// Packed 4-bit E2M1 weight words.
        qweight: &'a [u32],
        /// Per-16 `FP8_E4M3FN` scale bytes.
        scales: &'a [u8],
        /// Per-tensor FP32 global scale (`weight_scale_2`).
        global_scale: f32,
    },
}

impl DenseMatrixView<'_> {
    /// Human-readable quantization format name.
    #[must_use]
    pub const fn format_name(&self) -> &'static str {
        match self {
            Self::W4A16G128 { .. } => "W4A16_G128",
            Self::W4A16G32Asym { .. } => "W4A16_G32_ASYM",
            Self::W3A16G64 { .. } => "W3A16_G64",
            Self::Q8G128 { .. } => "Q8_0_G128",
            Self::Mxfp4G32 { .. } => "MXFP4_G32",
            Self::Nvfp4G16 { .. } => "NVFP4_G16",
        }
    }

    /// Validates matrix shape `(out_features, in_features)` and backing slice lengths.
    pub fn validate(&self, n: usize, k: usize) -> Result<(), CpuMoeError> {
        let check = |what, expected, actual| {
            if actual < expected {
                Err(CpuMoeError::BufferLengthMismatch {
                    what,
                    expected,
                    actual,
                })
            } else {
                Ok(())
            }
        };
        match *self {
            Self::W4A16G128 { qweight, scales } => {
                validate_u16_matrix(MoeWeightFormat::W4A16G128, qweight, scales, n, k)
            }
            Self::W4A16G32Asym { qweight, scales } => {
                validate_u16_matrix(MoeWeightFormat::W4A16G32Asym, qweight, scales, n, k)
            }
            Self::W3A16G64 { qweight, scales } => {
                validate_u16_matrix(MoeWeightFormat::W3A16G64, qweight, scales, n, k)
            }
            Self::Q8G128 { qweight, scales } => {
                validate_u16_matrix(MoeWeightFormat::Q8G128, qweight, scales, n, k)
            }
            Self::Mxfp4G32 { qweight, scales } => {
                validate_mxfp4_shape(n, k)?;
                check(
                    "qweight",
                    Mxfp4G32Spec::qweight_u32_count(n, k),
                    qweight.len(),
                )?;
                check("scales", Mxfp4G32Spec::scale_u8_count(n, k), scales.len())
            }
            Self::Nvfp4G16 {
                qweight,
                scales,
                global_scale,
            } => {
                if !global_scale.is_finite() {
                    return Err(CpuMoeError::InvalidArgument(
                        "NVFP4 global_scale must be finite",
                    ));
                }
                validate_nvfp4_shape(n, k)?;
                check(
                    "qweight",
                    Nvfp4G16Spec::qweight_u32_count(n, k),
                    qweight.len(),
                )?;
                check("scales", Nvfp4G16Spec::scale_u8_count(n, k), scales.len())
            }
        }
    }
}

/// Non-owning view of a tile-interleaved `[2 * inter, hidden]` Dense `gate_up` projection matrix.
#[derive(Debug, Clone, Copy)]
pub enum DenseGateUpView<'a> {
    /// FP16-scale tile-interleaved `gate_up` (`W4A16_G128`, `W4A16_G32_ASYM`, `W3A16_G64`, `Q8_0_G128`).
    Standard {
        /// Underlying FP16-scale quantization format.
        fmt: MoeWeightFormat,
        /// Tile-interleaved `[2 * inter, hidden]` quantized words.
        qweight: &'a [u32],
        /// Tile-interleaved `[2 * inter, hidden]` FP16 scales.
        scales: &'a [u16],
    },
    /// Tile-interleaved `MXFP4_G32` `[2 * inter, hidden]` `gate_up`.
    Mxfp4G32 {
        /// Tile-interleaved E2M1 weight words.
        qweight: &'a [u32],
        /// Tile-interleaved `UE8M0` scale bytes.
        scales: &'a [u8],
    },
    /// Tile-interleaved `NVFP4_G16` `[2 * inter, hidden]` `gate_up` with distinct gate/up global scales.
    Nvfp4G16 {
        /// Tile-interleaved E2M1 weight words.
        qweight: &'a [u32],
        /// Tile-interleaved `FP8_E4M3FN` scale bytes.
        scales: &'a [u8],
        /// Per-tensor FP32 global scale for `gate` tiles.
        gate_s2: f32,
        /// Per-tensor FP32 global scale for `up` tiles.
        up_s2: f32,
    },
}

fn validate_u16_matrix(
    fmt: MoeWeightFormat,
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<(), CpuMoeError> {
    if fmt == MoeWeightFormat::Nvfp4G16 {
        return Err(CpuMoeError::InvalidArgument(
            "use DenseMatrixView::Nvfp4G16 / DenseGateUpView::Nvfp4G16 for NVFP4_G16",
        ));
    }
    fmt.validate_shape(n, k)?;
    let exp_qw = fmt.qweight_u32_count(n, k);
    let exp_sc = fmt.scale_f16_count(n, k);
    if qweight.len() < exp_qw {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "qweight",
            expected: exp_qw,
            actual: qweight.len(),
        });
    }
    if scales.len() < exp_sc {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "scales",
            expected: exp_sc,
            actual: scales.len(),
        });
    }
    Ok(())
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
    if x_len < x_req {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "x_f16",
            expected: x_req,
            actual: x_len,
        });
    }
    if y_len < y_req {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "y_out",
            expected: y_req,
            actual: y_len,
        });
    }
    Ok((x_req, y_req))
}

#[inline]
fn swiglu_softcap_f16(mut g: f32, mut u: f32, gate_cap: f32, up_cap: f32) -> f32 {
    if gate_cap > 0.0 {
        g = (g / gate_cap).tanh() * gate_cap;
    }
    if up_cap > 0.0 {
        u = (u / up_cap).tanh() * up_cap;
    }
    swiglu_f16_round_scalar(g, u)
}

fn eval_u16_linear_f32(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    (fmt, qw, sc_w): (MoeWeightFormat, &[u32], &[u16]),
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out: &mut [f32],
) {
    let grp = fmt.group_size();
    let x_grps = k / grp;
    ensure_zeroed(&mut sc.x_f32, m * k);
    ensure_zeroed(&mut sc.x_bias, m * x_grps);
    for t in 0..m {
        prepare_x_f32(
            isa,
            fmt,
            &x_f16[t * k..(t + 1) * k],
            &mut sc.x_f32[t * k..(t + 1) * k],
            &mut sc.x_bias[t * x_grps..(t + 1) * x_grps],
            k,
        );
    }
    let total_tiles = n / 16;
    let qw_s = fmt.qweight_tile_u32_stride(k);
    let sc_s = fmt.scale_tile_f16_stride(k);
    let proj = if m > 1 {
        Projection::Prefill(fmt)
    } else {
        Projection::Decode(fmt)
    };
    let x_f32 = &sc.x_f32[..m * k];
    let x_bias = &sc.x_bias[..m * x_grps];
    let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());
    pool.run(|tid, nt| {
        let tb = (total_tiles * tid) / nt;
        let te = (total_tiles * (tid + 1)) / nt;
        if tb >= te {
            return;
        }
        let chunk_tiles = te - tb;
        let chunk_cols = chunk_tiles * 16;
        let mut local_y = vec![0.0f32; m * chunk_cols];
        let mut x_rows = [&[][..]; 8];
        let mut xb_rows = [&[][..]; 8];
        let mut toks = [0usize; 8];
        let wts = [1.0f32; 8];
        let mut base = 0usize;
        while base < m {
            let bn = 8.min(m - base);
            for j in 0..bn {
                let tok = base + j;
                x_rows[j] = &x_f32[tok * k..(tok + 1) * k];
                xb_rows[j] = &x_bias[tok * x_grps..(tok + 1) * x_grps];
                toks[j] = tok;
            }
            run_dn_batch(
                isa,
                proj,
                BatchX {
                    rows: &x_rows[..bn],
                    bias: &xb_rows[..bn],
                },
                TileWeights {
                    qw: &qw[tb * qw_s..],
                    sc: &sc_w[tb * sc_s..],
                },
                DownAccum {
                    token_indices: &toks[..bn],
                    route_weights: &wts[..bn],
                    y: &mut local_y,
                    hidden: chunk_cols,
                    acc: false,
                },
                TileRange {
                    begin: 0,
                    end: chunk_tiles,
                    k,
                },
            );
            base += bn;
        }
        let col_off = tb * 16;
        for t in 0..m {
            let src = &local_y[t * chunk_cols..(t + 1) * chunk_cols];
            // SAFETY: `[t * n + col_off .. t * n + col_off + chunk_cols]` is strictly disjoint across `tid`s.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    y_ptr.ptr().add(t * n + col_off),
                    chunk_cols,
                );
            }
        }
    });
}

enum Fp4LinearKind<'a> {
    Mxfp4 {
        qw: &'a [u32],
        sc: &'a [u8],
    },
    Nvfp4 {
        qw: &'a [u32],
        sc: &'a [u8],
        gs: f32,
    },
}

fn eval_fp4_linear_f32(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    kind: Fp4LinearKind<'_>,
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out: &mut [f32],
) {
    let total_x = m * k;
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    let use_bf16 = isa == CpuMoeIsa::Avx512Bf16;
    #[cfg(not(target_arch = "x86_64"))]
    let use_bf16 = false;

    if use_bf16 {
        #[cfg(target_arch = "x86_64")]
        {
            ensure_zeroed(&mut sc.x_bf16_pairs, total_x / 2);
            // SAFETY: `isa == Avx512Bf16` after `clamp_to_supported()`, `k % 64 == 0`.
            unsafe {
                pack_bf16_pairs_from_f16_avx512bf16(
                    &x_f16[..total_x],
                    &mut sc.x_bf16_pairs[..total_x / 2],
                    &BF16_PERM_STRIDE4,
                );
            }
        }
    } else {
        ensure_zeroed(&mut sc.x_f32, total_x);
        for (dst, &bits) in sc.x_f32[..total_x].iter_mut().zip(x_f16[..total_x].iter()) {
            *dst = f16_bits_to_f32(bits);
        }
    }

    let kblks = k / 64;
    let total_tiles = n / 16;
    let tile_qw = kblks * 128;
    let tile_sc = match kind {
        Fp4LinearKind::Mxfp4 { .. } => kblks * 32,
        Fp4LinearKind::Nvfp4 { .. } => kblks * 64,
    };
    let x_f32 = &sc.x_f32[..total_x.min(sc.x_f32.len())];
    #[cfg(target_arch = "x86_64")]
    let x_pairs = &sc.x_bf16_pairs[..(total_x / 2).min(sc.x_bf16_pairs.len())];
    let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());

    pool.run(|tid, nt| {
        let tb = (total_tiles * tid) / nt;
        let te = (total_tiles * (tid + 1)) / nt;
        let mut x_offs = [0usize; 4];
        let mut out_rows = [[0.0f32; 16]; 4];
        for tile in tb..te {
            let mut row = 0usize;
            while row < m {
                let cnt = 4.min(m - row);
                for (j, off) in x_offs.iter_mut().enumerate().take(cnt) {
                    *off = (row + j) * k;
                }
                match kind {
                    Fp4LinearKind::Mxfp4 { qw, sc: sc_b } => {
                        #[cfg(target_arch = "x86_64")]
                        let inp = if use_bf16 {
                            Mxfp4TileInput::Bf16Pairs(x_pairs)
                        } else {
                            Mxfp4TileInput::F32(x_f32)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let inp = Mxfp4TileInput::F32(x_f32);
                        dispatch_mxfp4_tile(
                            isa,
                            inp,
                            &x_offs[..cnt],
                            &qw[tile * tile_qw..(tile + 1) * tile_qw],
                            &sc_b[tile * tile_sc..(tile + 1) * tile_sc],
                            kblks,
                            &mut out_rows[..cnt],
                        );
                    }
                    Fp4LinearKind::Nvfp4 { qw, sc: sc_b, gs } => {
                        #[cfg(target_arch = "x86_64")]
                        let inp = if use_bf16 {
                            Nvfp4TileInput::Bf16Pairs(x_pairs)
                        } else {
                            Nvfp4TileInput::F32(x_f32)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let inp = Nvfp4TileInput::F32(x_f32);
                        dispatch_nvfp4_tile(
                            isa,
                            inp,
                            &x_offs[..cnt],
                            &qw[tile * tile_qw..(tile + 1) * tile_qw],
                            &sc_b[tile * tile_sc..(tile + 1) * tile_sc],
                            gs,
                            kblks,
                            &mut out_rows[..cnt],
                        );
                    }
                }
                for (j, vals) in out_rows.iter().enumerate().take(cnt) {
                    let dst_off = (row + j) * n + tile * 16;
                    // SAFETY: `tile` owns strictly disjoint 16-float column slices per worker `tid`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(vals.as_ptr(), y_ptr.ptr().add(dst_off), 16);
                    }
                }
                row += cnt;
            }
        }
    });
}

/// Executes a single-matrix quantized Dense linear projection `Y_f32[m, n] = X_f16[m, k] * W^T`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation single-matrix dense dispatcher"
)]
pub(crate) fn eval_dense_linear_f32_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    w: DenseMatrixView<'_>,
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out: &mut [f32],
) -> Result<(), CpuMoeError> {
    w.validate(n, k)?;
    check_dense_io(x_f16.len(), y_out.len(), m, n, k)?;
    if m == 0 {
        return Ok(());
    }
    let _guard = InferenceActiveGuard::acquire();
    match w {
        DenseMatrixView::W4A16G128 { qweight, scales } => eval_u16_linear_f32(
            pool,
            sc,
            isa,
            (MoeWeightFormat::W4A16G128, qweight, scales),
            x_f16,
            (m, n, k),
            y_out,
        ),
        DenseMatrixView::W4A16G32Asym { qweight, scales } => eval_u16_linear_f32(
            pool,
            sc,
            isa,
            (MoeWeightFormat::W4A16G32Asym, qweight, scales),
            x_f16,
            (m, n, k),
            y_out,
        ),
        DenseMatrixView::W3A16G64 { qweight, scales } => eval_u16_linear_f32(
            pool,
            sc,
            isa,
            (MoeWeightFormat::W3A16G64, qweight, scales),
            x_f16,
            (m, n, k),
            y_out,
        ),
        DenseMatrixView::Q8G128 { qweight, scales } => eval_u16_linear_f32(
            pool,
            sc,
            isa,
            (MoeWeightFormat::Q8G128, qweight, scales),
            x_f16,
            (m, n, k),
            y_out,
        ),
        DenseMatrixView::Mxfp4G32 { qweight, scales } => eval_fp4_linear_f32(
            pool,
            sc,
            isa,
            Fp4LinearKind::Mxfp4 {
                qw: qweight,
                sc: scales,
            },
            x_f16,
            (m, n, k),
            y_out,
        ),
        DenseMatrixView::Nvfp4G16 {
            qweight,
            scales,
            global_scale,
        } => eval_fp4_linear_f32(
            pool,
            sc,
            isa,
            Fp4LinearKind::Nvfp4 {
                qw: qweight,
                sc: scales,
                gs: global_scale,
            },
            x_f16,
            (m, n, k),
            y_out,
        ),
    }
    Ok(())
}

/// Executes a single-matrix quantized Dense linear projection into IEEE-754 FP16 bits.
#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation single-matrix dense FP16 dispatcher"
)]
pub(crate) fn eval_dense_linear_f16_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    w: DenseMatrixView<'_>,
    x_f16: &[u16],
    (m, n, k): (usize, usize, usize),
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let (_, y_req) = check_dense_io(x_f16.len(), y_out_f16.len(), m, n, k)?;
    if m == 0 {
        w.validate(n, k)?;
        return Ok(());
    }
    let mut y_f32 = vec![0.0f32; y_req];
    eval_dense_linear_f32_core(pool, sc, isa, w, x_f16, (m, n, k), &mut y_f32)?;
    convert_f32_to_f16(&y_f32, &mut y_out_f16[..y_req]);
    Ok(())
}

/// Executes a fused Dense tile-interleaved `gate_up` + (optional softcap) SwiGLU projection
/// `Y_f32[m, inter] = SwiGLU(X_f16[m, hidden] * W_gate^T, X_f16[m, hidden] * W_up^T)`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation dense gate_up_swiglu dispatcher"
)]
pub(crate) fn eval_dense_gate_up_swiglu_f32_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    w: DenseGateUpView<'_>,
    x_f16: &[u16],
    (m, inter, hidden, gate_cap, up_cap): (usize, usize, usize, f32, f32),
    y_out: &mut [f32],
) -> Result<(), CpuMoeError> {
    if !gate_cap.is_finite() || !up_cap.is_finite() {
        return Err(CpuMoeError::InvalidArgument(
            "SwiGLU softcap bounds must be finite",
        ));
    }
    let two_inter = inter
        .checked_mul(2)
        .ok_or(CpuMoeError::InvalidArgument("2 * inter overflow"))?;
    check_dense_io(x_f16.len(), y_out.len(), m, inter, hidden)?;

    match w {
        DenseGateUpView::Standard {
            fmt,
            qweight,
            scales,
        } => {
            validate_u16_matrix(fmt, qweight, scales, two_inter, hidden)?;
            if m == 0 {
                return Ok(());
            }
            if gate_cap > 0.0 || up_cap > 0.0 {
                let mut gu = vec![0.0f32; m * two_inter];
                eval_u16_linear_f32(
                    pool,
                    sc,
                    isa,
                    (fmt, qweight, scales),
                    x_f16,
                    (m, two_inter, hidden),
                    &mut gu,
                );
                apply_interleaved_swiglu(&gu, y_out, m, inter, gate_cap, up_cap);
                return Ok(());
            }
            let _guard = InferenceActiveGuard::acquire();
            let grp = fmt.group_size();
            let x_grps = hidden / grp;
            ensure_zeroed(&mut sc.x_f32, m * hidden);
            ensure_zeroed(&mut sc.x_bias, m * x_grps);
            for t in 0..m {
                prepare_x_f32(
                    isa,
                    fmt,
                    &x_f16[t * hidden..(t + 1) * hidden],
                    &mut sc.x_f32[t * hidden..(t + 1) * hidden],
                    &mut sc.x_bias[t * x_grps..(t + 1) * x_grps],
                    hidden,
                );
            }
            let total_tiles = inter / 16;
            let qw_s = fmt.qweight_tile_u32_stride(hidden);
            let sc_s = fmt.scale_tile_f16_stride(hidden);
            let proj = if m > 1 {
                Projection::Prefill(fmt)
            } else {
                Projection::Decode(fmt)
            };
            let x_f32 = &sc.x_f32[..m * hidden];
            let x_bias = &sc.x_bias[..m * x_grps];
            let y_ptr = SyncMutPtr::new(y_out.as_mut_ptr());
            pool.run(|tid, nt| {
                let tb = (total_tiles * tid) / nt;
                let te = (total_tiles * (tid + 1)) / nt;
                if tb >= te {
                    return;
                }
                let tn = te - tb;
                let (elem_off, elem_len) = (tb * 16, tn * 16);
                let mut x_rows = [&[][..]; 8];
                let mut xb_rows = [&[][..]; 8];
                let mut base = 0usize;
                while base < m {
                    let bn = 8.min(m - base);
                    let mut out_slices: [&mut [f32]; 8] = Default::default();
                    for j in 0..bn {
                        let tok = base + j;
                        x_rows[j] = &x_f32[tok * hidden..(tok + 1) * hidden];
                        xb_rows[j] = &x_bias[tok * x_grps..(tok + 1) * x_grps];
                        // SAFETY: `(tok, tb..te)` owns strictly disjoint `elem_len` floats in `y_out`.
                        out_slices[j] = unsafe {
                            std::slice::from_raw_parts_mut(
                                y_ptr.ptr().add(tok * inter + elem_off),
                                elem_len,
                            )
                        };
                    }
                    run_gu_batch_slices(
                        isa,
                        proj,
                        BatchX {
                            rows: &x_rows[..bn],
                            bias: &xb_rows[..bn],
                        },
                        TileWeights {
                            qw: &qweight[2 * tb * qw_s..],
                            sc: &scales[2 * tb * sc_s..],
                        },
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
            Ok(())
        }
        DenseGateUpView::Mxfp4G32 { qweight, scales } => {
            let mat = DenseMatrixView::Mxfp4G32 { qweight, scales };
            mat.validate(two_inter, hidden)?;
            if m == 0 {
                return Ok(());
            }
            let mut gu = vec![0.0f32; m * two_inter];
            eval_dense_linear_f32_core(pool, sc, isa, mat, x_f16, (m, two_inter, hidden), &mut gu)?;
            apply_interleaved_swiglu(&gu, y_out, m, inter, gate_cap, up_cap);
            Ok(())
        }
        DenseGateUpView::Nvfp4G16 {
            qweight,
            scales,
            gate_s2,
            up_s2,
        } => {
            if !gate_s2.is_finite() || !up_s2.is_finite() {
                return Err(CpuMoeError::InvalidArgument(
                    "NVFP4 gate/up global scales must be finite",
                ));
            }
            let mat = DenseMatrixView::Nvfp4G16 {
                qweight,
                scales,
                global_scale: 1.0,
            };
            mat.validate(two_inter, hidden)?;
            if m == 0 {
                return Ok(());
            }
            let mut gu = vec![0.0f32; m * two_inter];
            eval_dense_linear_f32_core(pool, sc, isa, mat, x_f16, (m, two_inter, hidden), &mut gu)?;
            for row in 0..m {
                let src = &gu[row * two_inter..(row + 1) * two_inter];
                let dst = &mut y_out[row * inter..(row + 1) * inter];
                for t in 0..(inter / 16) {
                    for r in 0..16 {
                        let g = src[(2 * t) * 16 + r] * gate_s2;
                        let u = src[(2 * t + 1) * 16 + r] * up_s2;
                        dst[t * 16 + r] = swiglu_softcap_f16(g, u, gate_cap, up_cap);
                    }
                }
            }
            Ok(())
        }
    }
}

fn apply_interleaved_swiglu(
    gu: &[f32],
    y_out: &mut [f32],
    m: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) {
    let two_inter = 2 * inter;
    for row in 0..m {
        let src = &gu[row * two_inter..(row + 1) * two_inter];
        let dst = &mut y_out[row * inter..(row + 1) * inter];
        for t in 0..(inter / 16) {
            for r in 0..16 {
                let g = src[(2 * t) * 16 + r];
                let u = src[(2 * t + 1) * 16 + r];
                dst[t * 16 + r] = swiglu_softcap_f16(g, u, gate_cap, up_cap);
            }
        }
    }
}

/// Executes a fused Dense `gate_up_swiglu` projection into IEEE-754 FP16 bits.
#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation dense gate_up_swiglu FP16 dispatcher"
)]
pub(crate) fn eval_dense_gate_up_swiglu_f16_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    w: DenseGateUpView<'_>,
    x_f16: &[u16],
    (m, inter, hidden, gate_cap, up_cap): (usize, usize, usize, f32, f32),
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let (_, y_req) = check_dense_io(x_f16.len(), y_out_f16.len(), m, inter, hidden)?;
    if m == 0 {
        return eval_dense_gate_up_swiglu_f32_core(
            pool,
            sc,
            isa,
            w,
            x_f16,
            (0, inter, hidden, gate_cap, up_cap),
            &mut [],
        );
    }
    let mut y_f32 = vec![0.0f32; y_req];
    eval_dense_gate_up_swiglu_f32_core(
        pool,
        sc,
        isa,
        w,
        x_f16,
        (m, inter, hidden, gate_cap, up_cap),
        &mut y_f32,
    )?;
    convert_f32_to_f16(&y_f32, &mut y_out_f16[..y_req]);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sum_squares_avx512(x: &[f32]) -> f32 {
    use core::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_reduce_add_ps, _mm512_setzero_ps,
    };
    let (n, ptr) = (x.len(), x.as_ptr());
    let (mut a0, mut a1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm512_loadu_ps(ptr.add(i));
        let v1 = _mm512_loadu_ps(ptr.add(i + 16));
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
        i += 32;
    }
    while i + 16 <= n {
        let v = _mm512_loadu_ps(ptr.add(i));
        a0 = _mm512_fmadd_ps(v, v, a0);
        i += 16;
    }
    let mut total = _mm512_reduce_add_ps(a0) + _mm512_reduce_add_ps(a1);
    while i < n {
        let v = *ptr.add(i);
        total += v * v;
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn scale_rmsnorm_avx512(
    x: &[f32],
    w: &[f32],
    rsqrt: f32,
    weight_offset: f32,
    out: &mut [f32],
) {
    use core::arch::x86_64::{
        _mm512_add_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
    };
    let n = x.len();
    let r_v = _mm512_set1_ps(rsqrt);
    let off_v = _mm512_set1_ps(weight_offset);
    let mut i = 0usize;
    while i + 16 <= n {
        let xv = _mm512_loadu_ps(x.as_ptr().add(i));
        let wv = _mm512_add_ps(_mm512_loadu_ps(w.as_ptr().add(i)), off_v);
        _mm512_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm512_mul_ps(_mm512_mul_ps(xv, r_v), wv),
        );
        i += 16;
    }
    while i < n {
        out[i] = x[i] * rsqrt * (w[i] + weight_offset);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_squares_avx2(x: &[f32]) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps,
        _mm_movehl_ps,
    };
    let (n, ptr) = (x.len(), x.as_ptr());
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(ptr.add(i));
        let v1 = _mm256_loadu_ps(ptr.add(i + 8));
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
        i += 16;
    }
    while i + 8 <= n {
        let v = _mm256_loadu_ps(ptr.add(i));
        a0 = _mm256_fmadd_ps(v, v, a0);
        i += 8;
    }
    let s = _mm256_add_ps(a0, a1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let s2 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    let mut total = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
    while i < n {
        let v = *ptr.add(i);
        total += v * v;
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_rmsnorm_avx2(
    x: &[f32],
    w: &[f32],
    rsqrt: f32,
    weight_offset: f32,
    out: &mut [f32],
) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let n = x.len();
    let r_v = _mm256_set1_ps(rsqrt);
    let off_v = _mm256_set1_ps(weight_offset);
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let wv = _mm256_add_ps(_mm256_loadu_ps(w.as_ptr().add(i)), off_v);
        _mm256_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm256_mul_ps(_mm256_mul_ps(xv, r_v), wv),
        );
        i += 8;
    }
    while i < n {
        out[i] = x[i] * rsqrt * (w[i] + weight_offset);
        i += 1;
    }
}

/// Computes single-vector FP32 RMSNorm `out[i] = x[i] / sqrt(mean(x^2) + eps) * (weight[i] + weight_offset)`.
///
/// Pass `weight_offset = 0.0` for standard Llama/Mistral RMSNorm or `1.0` for centered `(1 + w)`
/// Qwen3.5/Qwen4/Gemma RMSNorm.
pub fn rms_norm_f32(
    isa: CpuMoeIsa,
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
    if weight.len() < x.len() {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "weight",
            expected: x.len(),
            actual: weight.len(),
        });
    }
    if out.len() < x.len() {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "out",
            expected: x.len(),
            actual: out.len(),
        });
    }
    let n = x.len();
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    match isa {
        CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx512f + fma`; slice lengths validated above.
            let sum_sq = unsafe { sum_squares_avx512(x) };
            let rsqrt = 1.0f32 / (sum_sq / (n as f32) + eps).sqrt();
            // SAFETY: Same verified ISA and validated bounds (`weight.len() >= n`, `out.len() >= n`).
            unsafe { scale_rmsnorm_avx512(x, &weight[..n], rsqrt, weight_offset, &mut out[..n]) };
            return Ok(());
        }
        CpuMoeIsa::Avx2 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx2 + fma`; slice lengths validated above.
            let sum_sq = unsafe { sum_squares_avx2(x) };
            let rsqrt = 1.0f32 / (sum_sq / (n as f32) + eps).sqrt();
            // SAFETY: Same verified ISA and validated bounds.
            unsafe { scale_rmsnorm_avx2(x, &weight[..n], rsqrt, weight_offset, &mut out[..n]) };
            return Ok(());
        }
        CpuMoeIsa::Scalar => {}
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
    isa: CpuMoeIsa,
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
    let mut row_in = vec![0.0f32; hidden];
    let mut row_out = vec![0.0f32; hidden];
    for t in 0..m {
        for (dst, &bits) in row_in
            .iter_mut()
            .zip(x_f16[t * hidden..(t + 1) * hidden].iter())
        {
            *dst = f16_bits_to_f32(bits);
        }
        rms_norm_f32(
            isa,
            &row_in,
            &weight_f32[..hidden],
            eps,
            weight_offset,
            &mut row_out,
        )?;
        for (dst, &v) in out_f16[t * hidden..(t + 1) * hidden]
            .iter_mut()
            .zip(row_out.iter())
        {
            *dst = f32_to_f16_bits(v);
        }
    }
    Ok(())
}
