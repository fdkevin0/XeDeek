//! Pure-safe (`#![forbid(unsafe_code)]`) host-RAM Dense offload bridge wrapping
//! [`xedeek_cpu::CpuMoeEngine`] for hybrid GPU+CPU and pure-CPU Dense execution.

use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu::{
    rms_norm_rows_f16 as cpu_rms_norm_rows_f16, Borrowed, CpuMoeEngine, MoeWeightFormat, Owned,
    QuantGateUp, QuantMatrix, QuantScales,
};
use xedeek_model_io::PackedLinear;

use crate::EngineError;

struct UnpackedLinear {
    rows: usize,
    cols: usize,
    fmt: MoeWeightFormat,
    qw: Vec<u32>,
    scales: QuantScales<Owned>,
    global_scales: Vec<f32>,
}

fn unpack_packed_linear(packed: PackedLinear, owner: &str) -> Result<UnpackedLinear, EngineError> {
    let (rows, cols, fmt, qw, scales, global_scales) = match packed {
        PackedLinear::W4a16 { rows, cols, qw, sc } => (
            rows,
            cols,
            MoeWeightFormat::W4A16G128,
            qw,
            QuantScales::F16(sc),
            Vec::new(),
        ),
        PackedLinear::W4a16G32Asym { rows, cols, qw, sc } => (
            rows,
            cols,
            MoeWeightFormat::W4A16G32Asym,
            qw,
            QuantScales::F16(sc),
            Vec::new(),
        ),
        PackedLinear::Q8 { rows, cols, qw, sc } => (
            rows,
            cols,
            MoeWeightFormat::Q8G128,
            qw,
            QuantScales::F16(sc),
            Vec::new(),
        ),
        PackedLinear::Nvfp4 {
            rows,
            cols,
            qw,
            sc,
            global_scales,
        } => (
            rows,
            cols,
            MoeWeightFormat::Nvfp4G16,
            qw,
            QuantScales::U8(sc),
            global_scales,
        ),
        PackedLinear::Fp8E4M3 { rows, cols, qw, sc } => (
            rows,
            cols,
            MoeWeightFormat::Fp8E4M3,
            qw,
            QuantScales::F32(sc),
            Vec::new(),
        ),
        PackedLinear::F16 { .. }
        | PackedLinear::Mxfp8 { .. }
        | PackedLinear::Q6k { .. }
        | PackedLinear::Q5k { .. }
        | PackedLinear::LowBit { .. } => {
            return Err(EngineError::InvalidInput(format!(
                "{owner} does not support host-offloaded {:?}",
                packed.dtype()
            )));
        }
    };
    Ok(UnpackedLinear {
        rows,
        cols,
        fmt,
        qw,
        scales,
        global_scales,
    })
}

/// Owned host-RAM quantized Dense linear weight matrix `[out_features, in_features]`.
#[derive(Debug, Clone)]
pub struct HostLinearWeight {
    out_features: usize,
    in_features: usize,
    data: QuantMatrix<Owned>,
}

impl HostLinearWeight {
    /// Validates shape, scale kind, and buffer lengths, returning an owned host linear weight.
    pub fn new(
        out_features: usize,
        in_features: usize,
        data: QuantMatrix<Owned>,
    ) -> Result<Self, EngineError> {
        data.validate(out_features, in_features)?;
        Ok(Self {
            out_features,
            in_features,
            data,
        })
    }
    /// Output feature width (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.out_features
    }
    /// Input feature width (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.in_features
    }
    /// Human-readable quantization format name.
    #[must_use]
    pub const fn format_name(&self) -> &'static str {
        self.data.format_name()
    }
    /// Total owned weight and scale bytes in host RAM.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.data.byte_len()
    }
    /// Borrows this owned matrix as a zero-copy [`QuantMatrix<Borrowed<'_>>`].
    #[must_use]
    pub fn as_view(&self) -> QuantMatrix<Borrowed<'_>> {
        self.data.as_borrowed()
    }
}

impl TryFrom<PackedLinear> for HostLinearWeight {
    type Error = EngineError;

    fn try_from(packed: PackedLinear) -> Result<Self, Self::Error> {
        let u = unpack_packed_linear(packed, "HostLinearWeight")?;
        let gs = u.global_scales.first().copied().unwrap_or(1.0);
        if u.global_scales.iter().any(|&s| s.to_bits() != gs.to_bits()) {
            return Err(EngineError::InvalidInput(
                "PackedLinear::Nvfp4 with multiple distinct global_scales requires HostGateUpWeight".into(),
            ));
        }
        Self::new(u.rows, u.cols, QuantMatrix::new(u.fmt, u.qw, u.scales, gs))
    }
}

/// Owned host-RAM tile-interleaved `[2 * inter_features, in_features]` quantized Dense `gate_up` weight.
#[derive(Debug, Clone)]
pub struct HostGateUpWeight {
    inter_features: usize,
    in_features: usize,
    data: QuantGateUp<Owned>,
}

impl HostGateUpWeight {
    /// Validates tile-interleaved shape, scale kind, and buffer lengths.
    pub fn new(
        inter_features: usize,
        in_features: usize,
        data: QuantGateUp<Owned>,
    ) -> Result<Self, EngineError> {
        data.validate(inter_features, in_features)?;
        Ok(Self {
            inter_features,
            in_features,
            data,
        })
    }
    /// Intermediate SwiGLU width (`inter`, half of the stored `2 * inter` rows).
    #[must_use]
    pub const fn inter_features(&self) -> usize {
        self.inter_features
    }
    /// Input hidden width (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.in_features
    }
    /// Total owned weight and scale bytes in host RAM.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.data.byte_len()
    }
    /// Borrows this owned tile-interleaved `gate_up` matrix as a zero-copy [`QuantGateUp<Borrowed<'_>>`].
    #[must_use]
    pub fn as_view(&self) -> QuantGateUp<Borrowed<'_>> {
        self.data.as_borrowed()
    }
}

impl TryFrom<PackedLinear> for HostGateUpWeight {
    type Error = EngineError;

    fn try_from(packed: PackedLinear) -> Result<Self, Self::Error> {
        let u = unpack_packed_linear(packed, "HostGateUpWeight")?;
        if u.rows == 0 || !u.rows.is_multiple_of(2) {
            return Err(EngineError::InvalidInput(format!(
                "HostGateUpWeight requires even non-zero rows (2 * inter), got {}",
                u.rows
            )));
        }
        if u.global_scales.len() > 2 {
            return Err(EngineError::InvalidInput(format!(
                "HostGateUpWeight expects at most 2 NVFP4 global_scales, got {}",
                u.global_scales.len()
            )));
        }
        let g = u.global_scales.first().copied().unwrap_or(1.0);
        let up = u.global_scales.get(1).copied().unwrap_or(g);
        Self::new(
            u.rows / 2,
            u.cols,
            QuantGateUp::new(u.fmt, u.qw, u.scales, g, up),
        )
    }
}

/// Owned host-RAM Dense SwiGLU MLP block (`rms_norm -> gate_up_swiglu -> down + residual`).
#[derive(Debug, Clone)]
pub struct HostDenseMlpBlock {
    /// FP32 RMSNorm weights (`[hidden]`).
    pub norm_weight: Vec<f32>,
    /// RMSNorm variance epsilon (`>= 0`, finite).
    pub eps: f32,
    /// Additive offset applied to `norm_weight` (`0.0` for Llama/Mistral, `1.0` for Qwen3.5/Gemma).
    pub weight_offset: f32,
    /// Tile-interleaved `[2 * inter, hidden]` `gate_up` projection.
    pub gate_up: HostGateUpWeight,
    /// `[hidden, inter]` `down` projection.
    pub down: HostLinearWeight,
    /// Optional softcap applied to `gate` pre-activation (`<= 0.0` disables).
    pub gate_cap: f32,
    /// Optional softcap applied to `up` pre-activation (`<= 0.0` disables).
    pub up_cap: f32,
}

impl HostDenseMlpBlock {
    /// Hidden width (`H`) of the residual stream.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.gate_up.in_features()
    }
    /// Intermediate SwiGLU width (`I`).
    #[must_use]
    pub const fn inter_size(&self) -> usize {
        self.gate_up.inter_features()
    }
    /// Validates dimensional consistency and scalar hyperparameters across the MLP block.
    pub fn validate(&self) -> Result<(), EngineError> {
        let (h, i) = (self.hidden_size(), self.inter_size());
        if self.norm_weight.len() != h {
            return Err(EngineError::InvalidInput(format!(
                "HostDenseMlpBlock norm_weight len {} != hidden_size {h}",
                self.norm_weight.len()
            )));
        }
        let params_ok = self.eps.is_finite()
            && self.eps >= 0.0
            && self.weight_offset.is_finite()
            && self.gate_cap.is_finite()
            && self.up_cap.is_finite();
        if !params_ok {
            return Err(EngineError::InvalidInput(
                "HostDenseMlpBlock hyperparameters must be finite with eps >= 0".into(),
            ));
        }
        if self.down.in_features() != i || self.down.out_features() != h {
            return Err(EngineError::InvalidInput(format!(
                "HostDenseMlpBlock down shape [{}, {}] mismatches [hidden={h}, inter={i}]",
                self.down.out_features(),
                self.down.in_features()
            )));
        }
        Ok(())
    }
}

/// Pure-safe CPU Dense offload bridge wrapping a persistent [`CpuMoeEngine`].
#[derive(Debug, Clone, Copy)]
pub struct CpuDenseOffload<'a> {
    engine: &'a CpuMoeEngine,
}

impl<'a> CpuDenseOffload<'a> {
    /// Creates a Dense offload bridge backed by `engine`.
    #[must_use]
    pub const fn new(engine: &'a CpuMoeEngine) -> Self {
        Self { engine }
    }
    /// Underlying [`CpuMoeEngine`] reference.
    #[must_use]
    pub const fn engine(self) -> &'a CpuMoeEngine {
        self.engine
    }
    /// Executes a single-matrix Dense linear projection `Y_f32[M, N] = X_f16[M, K] * W^T`.
    pub fn linear_f32(
        self,
        w: &HostLinearWeight,
        x: &[u16],
        m: usize,
        y: &mut [f32],
    ) -> Result<(), EngineError> {
        let (n, k) = (w.out_features(), w.in_features());
        Ok(self.engine.dense_linear_f32(w.as_view(), x, m, n, k, y)?)
    }
    /// Executes a single-matrix Dense linear projection `Y_f16[M, N] = X_f16[M, K] * W^T`.
    pub fn linear_f16(
        self,
        w: &HostLinearWeight,
        x: &[u16],
        m: usize,
        y: &mut [u16],
    ) -> Result<(), EngineError> {
        let (n, k) = (w.out_features(), w.in_features());
        Ok(self.engine.dense_linear_f16(w.as_view(), x, m, n, k, y)?)
    }
    /// Executes a fused tile-interleaved `gate_up` + (optional softcap) SwiGLU projection into FP32.
    pub fn gate_up_swiglu_f32(
        self,
        w: &HostGateUpWeight,
        x: &[u16],
        m: usize,
        gc: f32,
        uc: f32,
        y: &mut [f32],
    ) -> Result<(), EngineError> {
        let (i, k) = (w.inter_features(), w.in_features());
        Ok(self
            .engine
            .dense_gate_up_swiglu_f32(w.as_view(), x, m, i, k, gc, uc, y)?)
    }
    /// Executes a fused tile-interleaved `gate_up` + (optional softcap) SwiGLU projection into FP16.
    pub fn gate_up_swiglu_f16(
        self,
        w: &HostGateUpWeight,
        x: &[u16],
        m: usize,
        gc: f32,
        uc: f32,
        y: &mut [u16],
    ) -> Result<(), EngineError> {
        let (i, k) = (w.inter_features(), w.in_features());
        Ok(self
            .engine
            .dense_gate_up_swiglu_f16(w.as_view(), x, m, i, k, gc, uc, y)?)
    }
    /// Executes batched FP16 RMSNorm across `m` rows of width `h`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors xedeek_cpu::rms_norm_rows_f16 zero-allocation slice ABI"
    )]
    pub fn rms_norm_rows_f16(
        self,
        x: &[u16],
        w: &[f32],
        m: usize,
        h: usize,
        eps: f32,
        off: f32,
        out: &mut [u16],
    ) -> Result<(), EngineError> {
        let isa = self.engine.active_isa();
        Ok(cpu_rms_norm_rows_f16(isa, x, w, m, h, eps, off, out)?)
    }
    /// Executes a full Dense MLP residual block `h <- h + down(swiglu(gate_up(rms_norm(h))))` on CPU.
    pub fn eval_mlp_residual_f16(
        self,
        b: &HostDenseMlpBlock,
        res: &mut [u16],
        m: usize,
    ) -> Result<(), EngineError> {
        b.validate()?;
        let (h, i) = (b.hidden_size(), b.inter_size());
        let th = m
            .checked_mul(h)
            .ok_or_else(|| EngineError::InvalidInput("m * hidden overflow".into()))?;
        if res.len() < th {
            return Err(EngineError::InvalidInput(format!(
                "residual_f16 len {} < {th}",
                res.len()
            )));
        }
        if m == 0 {
            return Ok(());
        }
        let ti = m
            .checked_mul(i)
            .ok_or_else(|| EngineError::InvalidInput("m * inter overflow".into()))?;
        let (mut norm, mut mid, mut dn) = (vec![0u16; th], vec![0u16; ti], vec![0.0f32; th]);
        self.rms_norm_rows_f16(
            &res[..th],
            &b.norm_weight,
            m,
            h,
            b.eps,
            b.weight_offset,
            &mut norm,
        )?;
        self.gate_up_swiglu_f16(&b.gate_up, &norm, m, b.gate_cap, b.up_cap, &mut mid)?;
        self.linear_f32(&b.down, &mid, m, &mut dn)?;
        for (dst, &delta) in res[..th].iter_mut().zip(&dn) {
            *dst = f32_to_f16_bits(f16_bits_to_f32(*dst) + delta);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_core::quant::mxfp4::pack_mxfp4_from_hf_blocks;
    use xedeek_core::quant::nvfp4::{
        dequantize_unpack_nvfp4_g16, interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16,
        ref_gemm_nvfp4_g16,
    };
    use xedeek_core::quant::q8::{quantize_pack_q8_g128, ref_gemm_q8_g128};
    use xedeek_core::quant::w3a16::{quantize_pack_w3a16_g64, W3A16G64Spec};
    use xedeek_core::quant::w4a16::{
        dequantize_unpack_w4a16_g128, quantize_pack_w4a16_g128, ref_gemm_w4a16_g128,
    };
    use xedeek_core::quant::w4a16_g32_asym::quantize_pack_w4a16_g32_asym;

    fn synth_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        let mut s = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }
    fn synth_f16(len: usize, seed: usize, scale: f32) -> Vec<u16> {
        synth_f32(len, seed, scale)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect()
    }
    fn cos(a: &[f64], b: &[f64]) -> f64 {
        let (d, na, nb) = a
            .iter()
            .zip(b)
            .fold((0.0, 0.0, 0.0), |(d, x, y), (&u, &v)| {
                (d + u * v, x + u * u, y + v * v)
            });
        d / (na.sqrt() * nb.sqrt())
    }
    fn to_f64(xs: &[f32]) -> Vec<f64> {
        xs.iter().map(|&v| f64::from(v)).collect()
    }
    fn f16_f64(xs: &[u16]) -> Vec<f64> {
        xs.iter().map(|&b| f64::from(f16_bits_to_f32(b))).collect()
    }
    fn hlin(p: PackedLinear) -> HostLinearWeight {
        HostLinearWeight::try_from(p).unwrap()
    }
    fn hgu(p: PackedLinear) -> HostGateUpWeight {
        HostGateUpWeight::try_from(p).unwrap()
    }

    fn interleave_w4(
        g_qw: &[u32],
        g_sc: &[u16],
        u_qw: &[u32],
        u_sc: &[u16],
        i: usize,
        h: usize,
    ) -> (Vec<u32>, Vec<u16>) {
        let (qs, ss) = (
            MoeWeightFormat::W4A16G128.qweight_tile_u32_stride(h),
            MoeWeightFormat::W4A16G128.scale_tile_f16_stride(h),
        );
        let (mut qw, mut sc) = (
            Vec::with_capacity(g_qw.len() * 2),
            Vec::with_capacity(g_sc.len() * 2),
        );
        for t in 0..(i / 16) {
            qw.extend_from_slice(&g_qw[t * qs..(t + 1) * qs]);
            qw.extend_from_slice(&u_qw[t * qs..(t + 1) * qs]);
            sc.extend_from_slice(&g_sc[t * ss..(t + 1) * ss]);
            sc.extend_from_slice(&u_sc[t * ss..(t + 1) * ss]);
        }
        (qw, sc)
    }

    fn ref_mlp_fp64(
        x: &[u16],
        nw: &[f32],
        (wg, wu, wd): (&[f32], &[f32], &[f32]),
        (m, h, i): (usize, usize, usize),
        (eps, off, gc, uc): (f32, f32, f32, f32),
    ) -> Vec<f64> {
        let cap = |v: f64, c: f32| {
            if c > 0.0 {
                (v / f64::from(c)).tanh() * f64::from(c)
            } else {
                v
            }
        };
        let mut out = vec![0.0f64; m * h];
        for tok in 0..m {
            let xr = f16_f64(&x[tok * h..(tok + 1) * h]);
            let inv =
                1.0 / (xr.iter().map(|v| v * v).sum::<f64>() / (h as f64) + f64::from(eps)).sqrt();
            let norm: Vec<f64> = xr
                .iter()
                .zip(nw)
                .map(|(&v, &w)| v * inv * (f64::from(w) + f64::from(off)))
                .collect();
            let mid: Vec<f64> = (0..i)
                .map(|r| {
                    let g = cap((0..h).map(|k| norm[k] * f64::from(wg[r * h + k])).sum(), gc);
                    let u = cap((0..h).map(|k| norm[k] * f64::from(wu[r * h + k])).sum(), uc);
                    (g / (1.0 + (-g).exp())) * u
                })
                .collect();
            for r in 0..h {
                out[tok * h + r] = xr[r]
                    + (0..i)
                        .map(|k| mid[k] * f64::from(wd[r * i + k]))
                        .sum::<f64>();
            }
        }
        out
    }

    fn check_lin_pair(
        off: CpuDenseOffload<'_>,
        w: &HostLinearWeight,
        x1: &[u16],
        x3: &[u16],
        r1: &[f32],
        r3: &[f32],
    ) {
        for (x, m, rf) in [(x1, 1usize, r1), (x3, 3usize, r3)] {
            let (mut y32, mut y16) = (
                vec![0.0f32; m * w.out_features()],
                vec![0u16; m * w.out_features()],
            );
            off.linear_f32(w, x, m, &mut y32).unwrap();
            off.linear_f16(w, x, m, &mut y16).unwrap();
            let r64 = to_f64(rf);
            assert!(cos(&to_f64(&y32), &r64) >= 0.9999 && cos(&f16_f64(&y16), &r64) >= 0.9999);
        }
    }

    fn check_mlp(
        off: CpuDenseOffload<'_>,
        b: &HostDenseMlpBlock,
        deq: (&[f32], &[f32], &[f32]),
        x: &[u16],
        m: usize,
        split: bool,
    ) {
        let (h, i) = (b.hidden_size(), b.inter_size());
        let rf = ref_mlp_fp64(
            x,
            &b.norm_weight,
            deq,
            (m, h, i),
            (b.eps, b.weight_offset, b.gate_cap, b.up_cap),
        );
        let mut got = x.to_vec();
        off.eval_mlp_residual_f16(b, &mut got, m).unwrap();
        assert!(cos(&f16_f64(&got), &rf) >= 0.9999);
        if split {
            let (mut g32, mut g16) = (vec![0.0f32; m * i], vec![0u16; m * i]);
            off.gate_up_swiglu_f32(&b.gate_up, x, m, b.gate_cap, b.up_cap, &mut g32)
                .unwrap();
            off.gate_up_swiglu_f16(&b.gate_up, x, m, b.gate_cap, b.up_cap, &mut g16)
                .unwrap();
            assert!(cos(&to_f64(&g32), &f16_f64(&g16)) >= 0.9999);
        }
    }

    #[test]
    fn packed_linear_conversion_and_format_constructors() {
        let ((n, k), src) = ((32usize, 128usize), synth_f32(32 * 128, 11, 0.5));
        let (qw, sc) = quantize_pack_w4a16_g128(&src, n, k).unwrap();
        let w4_ptr = qw.as_ptr();
        let w4 = hlin(PackedLinear::W4a16 {
            rows: n,
            cols: k,
            qw,
            sc,
        });
        assert_eq!(
            (w4.out_features(), w4.in_features(), w4.format_name()),
            (n, k, "W4A16_G128")
        );
        assert!(w4.byte_len() > 0 && w4.as_view().qweight.as_ptr() == w4_ptr);

        let (qw, sc) = quantize_pack_w4a16_g32_asym(&src, n, k).unwrap();
        let wa = hlin(PackedLinear::W4a16G32Asym {
            rows: n,
            cols: k,
            qw,
            sc,
        });
        assert_eq!(wa.format_name(), "W4A16_G32_ASYM");
        let (qw, sc) = quantize_pack_q8_g128(&src, n, k).unwrap();
        assert_eq!(
            hlin(PackedLinear::Q8 {
                rows: n,
                cols: k,
                qw,
                sc
            })
            .format_name(),
            "Q8_0_G128"
        );
        let (nqw, nsc, gs) = quantize_pack_nvfp4_g16(&src, n, k).unwrap();
        let nv = hlin(PackedLinear::Nvfp4 {
            rows: n,
            cols: k,
            qw: nqw.clone(),
            sc: nsc.clone(),
            global_scales: vec![gs],
        });
        assert_eq!(nv.format_name(), "NVFP4_G16");

        let (mut w3q, mut w3s) = (
            vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)],
            vec![0u16; W3A16G64Spec::scales_f16_count(n, k)],
        );
        quantize_pack_w3a16_g64(&src, n, k, &mut w3q, &mut w3s).unwrap();
        let w3_m = QuantMatrix::new(MoeWeightFormat::W3A16G64, w3q, QuantScales::F16(w3s), 1.0);
        assert_eq!(
            HostLinearWeight::new(n, k, w3_m).unwrap().format_name(),
            "W3A16_G64"
        );

        let (b, s) = (vec![0x21u8; n * (k / 2)], vec![127u8; n * (k / 32)]);
        let (mqw, msc) = pack_mxfp4_from_hf_blocks(&b, &s, n, k).unwrap();
        let mx_m = QuantMatrix::new(MoeWeightFormat::Mxfp4G32, mqw, QuantScales::U8(msc), 1.0);
        assert_eq!(
            HostLinearWeight::new(n, k, mx_m).unwrap().format_name(),
            "MXFP4_G32"
        );

        let bad_f16 = PackedLinear::F16 {
            rows: n,
            cols: k,
            weights: vec![0u8; n * k * 2],
        };
        let bad_nv = PackedLinear::Nvfp4 {
            rows: n,
            cols: k,
            qw: nqw,
            sc: nsc,
            global_scales: vec![gs, gs * 2.0],
        };
        assert!(
            HostLinearWeight::try_from(bad_f16).is_err()
                && HostLinearWeight::try_from(bad_nv).is_err()
        );
    }

    #[test]
    fn linear_f32_and_f16_match_reference_across_formats() {
        let eng = CpuMoeEngine::try_new(2).unwrap();
        let (off, (n, k)) = (CpuDenseOffload::new(&eng), (32usize, 128usize));
        let (w_src, x1, x3) = (
            synth_f32(n * k, 23, 0.4),
            synth_f16(k, 31, 0.8),
            synth_f16(3 * k, 37, 0.8),
        );

        let (qw, sc) = quantize_pack_w4a16_g128(&w_src, n, k).unwrap();
        let (r1, r3) = (
            ref_gemm_w4a16_g128(&x1, &qw, &sc, 1, n, k).unwrap(),
            ref_gemm_w4a16_g128(&x3, &qw, &sc, 3, n, k).unwrap(),
        );
        check_lin_pair(
            off,
            &hlin(PackedLinear::W4a16 {
                rows: n,
                cols: k,
                qw,
                sc,
            }),
            &x1,
            &x3,
            &r1,
            &r3,
        );

        let (qw, sc) = quantize_pack_q8_g128(&w_src, n, k).unwrap();
        let (r1, r3) = (
            ref_gemm_q8_g128(&x1, &qw, &sc, 1, n, k).unwrap(),
            ref_gemm_q8_g128(&x3, &qw, &sc, 3, n, k).unwrap(),
        );
        check_lin_pair(
            off,
            &hlin(PackedLinear::Q8 {
                rows: n,
                cols: k,
                qw,
                sc,
            }),
            &x1,
            &x3,
            &r1,
            &r3,
        );

        let (qw, sc, gs) = quantize_pack_nvfp4_g16(&w_src, n, k).unwrap();
        let (r1, r3) = (
            ref_gemm_nvfp4_g16(&x1, &qw, &sc, gs, 1, n, k).unwrap(),
            ref_gemm_nvfp4_g16(&x3, &qw, &sc, gs, 3, n, k).unwrap(),
        );
        let w = hlin(PackedLinear::Nvfp4 {
            rows: n,
            cols: k,
            qw,
            sc,
            global_scales: vec![gs],
        });
        check_lin_pair(off, &w, &x1, &x3, &r1, &r3);
    }

    #[test]
    fn eval_mlp_residual_f16_w4a16_and_nvfp4_match_fp64_reference() {
        let eng = CpuMoeEngine::try_new(2).unwrap();
        let off = CpuDenseOffload::new(&eng);

        let (h, i, m) = (128usize, 128usize, 3usize);
        let (gq, gs) = quantize_pack_w4a16_g128(&synth_f32(i * h, 43, 0.25), i, h).unwrap();
        let (uq, us) = quantize_pack_w4a16_g128(&synth_f32(i * h, 47, 0.25), i, h).unwrap();
        let (dq, ds) = quantize_pack_w4a16_g128(&synth_f32(h * i, 53, 0.25), h, i).unwrap();
        let dg = dequantize_unpack_w4a16_g128(&gq, &gs, i, h).unwrap();
        let du = dequantize_unpack_w4a16_g128(&uq, &us, i, h).unwrap();
        let dd = dequantize_unpack_w4a16_g128(&dq, &ds, h, i).unwrap();
        let (guq, gus) = interleave_w4(&gq, &gs, &uq, &us, i, h);
        let w4_blk = HostDenseMlpBlock {
            norm_weight: synth_f32(h, 41, 0.3).into_iter().map(|v| v + 1.0).collect(),
            eps: 1e-5,
            weight_offset: 0.0,
            gate_cap: 0.0,
            up_cap: 0.0,
            gate_up: hgu(PackedLinear::W4a16 {
                rows: 2 * i,
                cols: h,
                qw: guq,
                sc: gus,
            }),
            down: hlin(PackedLinear::W4a16 {
                rows: h,
                cols: i,
                qw: dq,
                sc: ds,
            }),
        };
        check_mlp(
            off,
            &w4_blk,
            (&dg, &du, &dd),
            &synth_f16(m * h, 59, 0.6),
            m,
            true,
        );

        let (h, i, m) = (128usize, 64usize, 2usize);
        let (gq, gs, g2) = quantize_pack_nvfp4_g16(&synth_f32(i * h, 67, 0.25), i, h).unwrap();
        let (uq, us, u2) = quantize_pack_nvfp4_g16(&synth_f32(i * h, 71, 0.25), i, h).unwrap();
        let (dq, ds, d2) = quantize_pack_nvfp4_g16(&synth_f32(h * i, 73, 0.25), h, i).unwrap();
        let dg = dequantize_unpack_nvfp4_g16(&gq, &gs, g2, i, h).unwrap();
        let du = dequantize_unpack_nvfp4_g16(&uq, &us, u2, i, h).unwrap();
        let dd = dequantize_unpack_nvfp4_g16(&dq, &ds, d2, h, i).unwrap();
        let (guq, gus) = interleave_nvfp4_gate_up(&gq, &gs, &uq, &us, i, h).unwrap();
        let nv_blk = HostDenseMlpBlock {
            norm_weight: synth_f32(h, 61, 0.2),
            eps: 1e-6,
            weight_offset: 1.0,
            gate_cap: 7.0,
            up_cap: 7.0,
            gate_up: hgu(PackedLinear::Nvfp4 {
                rows: 2 * i,
                cols: h,
                qw: guq,
                sc: gus,
                global_scales: vec![g2, u2],
            }),
            down: hlin(PackedLinear::Nvfp4 {
                rows: h,
                cols: i,
                qw: dq,
                sc: ds,
                global_scales: vec![d2],
            }),
        };
        check_mlp(
            off,
            &nv_blk,
            (&dg, &du, &dd),
            &synth_f16(m * h, 79, 0.5),
            m,
            false,
        );
    }

    #[test]
    fn mlp_block_validation_rejects_mismatched_shapes() {
        let eng = CpuMoeEngine::try_new(1).unwrap();
        let (off, h, i) = (CpuDenseOffload::new(&eng), 128usize, 128usize);
        let (guq, gus) = quantize_pack_w4a16_g128(&vec![0.0f32; 2 * i * h], 2 * i, h).unwrap();
        let (dq, ds) = quantize_pack_w4a16_g128(&vec![0.0f32; h * i], h, i).unwrap();
        let gate_up = hgu(PackedLinear::W4a16 {
            rows: 2 * i,
            cols: h,
            qw: guq,
            sc: gus,
        });
        let down = hlin(PackedLinear::W4a16 {
            rows: h,
            cols: i,
            qw: dq,
            sc: ds,
        });
        let bad = HostDenseMlpBlock {
            norm_weight: vec![1.0; h - 1],
            eps: 1e-5,
            weight_offset: 0.0,
            gate_up: gate_up.clone(),
            down: down.clone(),
            gate_cap: 0.0,
            up_cap: 0.0,
        };
        assert!(bad.validate().is_err());
        let ok = HostDenseMlpBlock {
            norm_weight: vec![1.0; h],
            eps: 1e-5,
            weight_offset: 0.0,
            gate_up,
            down,
            gate_cap: 0.0,
            up_cap: 0.0,
        };
        assert!(off
            .eval_mlp_residual_f16(&ok, &mut vec![0u16; h - 1], 1)
            .is_err());
    }

    #[test]
    fn fp8_e4m3_cpu_linear_and_mlp_residual_match_reference() {
        use xedeek_core::quant::mxfp8::{
            dequantize_unpack_fp8_e4m3, pack_fp8_e4m3_from_raw, ref_gemm_fp8_e4m3,
        };

        let eng = CpuMoeEngine::try_new(2).unwrap();
        let (off, m, h, i) = (CpuDenseOffload::new(&eng), 3usize, 128usize, 128usize);
        let mk_raw = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|idx| {
                    let mag = (16 + ((idx.wrapping_mul(11) + seed) % 64)) as u8;
                    let sign = (((idx.wrapping_mul(5) + seed) & 1) as u8) << 7;
                    sign | mag
                })
                .collect()
        };
        let g_sc: Vec<f32> = (0..i).map(|r| 0.002 + (r % 5) as f32 * 0.0005).collect();
        let u_sc: Vec<f32> = (0..i).map(|r| 0.003 + (r % 4) as f32 * 0.0004).collect();
        let d_sc = vec![0.0025f32];

        let (gq, gs) = pack_fp8_e4m3_from_raw(&mk_raw(i * h, 1), &g_sc, i, h).unwrap();
        let (uq, us) = pack_fp8_e4m3_from_raw(&mk_raw(i * h, 2), &u_sc, i, h).unwrap();
        let (dq, ds) = pack_fp8_e4m3_from_raw(&mk_raw(h * i, 3), &d_sc, h, i).unwrap();

        let dg = dequantize_unpack_fp8_e4m3(&gq, &gs, i, h).unwrap();
        let du = dequantize_unpack_fp8_e4m3(&uq, &us, i, h).unwrap();
        let dd = dequantize_unpack_fp8_e4m3(&dq, &ds, h, i).unwrap();

        // Single linear_f32 matches ref_gemm_fp8_e4m3 tightly.
        let down = hlin(PackedLinear::Fp8E4M3 {
            rows: h,
            cols: i,
            qw: dq.clone(),
            sc: ds.clone(),
        });
        let x = synth_f16(m * i, 9, 0.5);
        let mut y_cpu = vec![0.0f32; m * h];
        off.linear_f32(&down, &x, m, &mut y_cpu).unwrap();
        let y_ref = ref_gemm_fp8_e4m3(&x, &dq, &ds, m, h, i).unwrap();
        let lin_err = y_cpu
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(lin_err <= 1e-4, "fp8 linear_f32 max_err={lin_err}");

        // Full FP8_E4M3 MLP residual block (concatenated gate_up + down) matches FP64 reference.
        let mut gu_qw = gq;
        gu_qw.extend_from_slice(&uq);
        let mut gu_sc = gs;
        gu_sc.extend_from_slice(&us);
        let fp8_blk = HostDenseMlpBlock {
            norm_weight: synth_f32(h, 41, 0.2),
            eps: 1e-6,
            weight_offset: 1.0,
            gate_cap: 7.0,
            up_cap: 7.0,
            gate_up: hgu(PackedLinear::Fp8E4M3 {
                rows: 2 * i,
                cols: h,
                qw: gu_qw,
                sc: gu_sc,
            }),
            down,
        };
        check_mlp(
            off,
            &fp8_blk,
            (&dg, &du, &dd),
            &synth_f16(m * h, 53, 0.5),
            m,
            false,
        );
    }
}
