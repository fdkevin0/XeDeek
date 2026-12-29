//! Pure-safe (`#![forbid(unsafe_code)]`) host-RAM Dense offload bridge wrapping
//! [`xedeek_cpu::CpuMoeEngine`] for hybrid GPU+CPU and pure-CPU Dense execution.

#![allow(
    dead_code,
    reason = "public API re-exported from xedeek_engine::lib after PR 2 integration"
)]

use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu::{
    rms_norm_rows_f16 as cpu_rms_norm_rows_f16, CpuMoeEngine, DenseGateUpView, DenseMatrixView,
    MoeWeightFormat,
};
use xedeek_model_io::PackedLinear;

use crate::EngineError;

const TILE_N: usize = 16;

#[derive(Debug, Clone)]
enum HostLinearData {
    W4A16G128 {
        qweight: Vec<u32>,
        scales: Vec<u16>,
    },
    W4A16G32Asym {
        qweight: Vec<u32>,
        scales: Vec<u16>,
    },
    W3A16G64 {
        qweight: Vec<u32>,
        scales: Vec<u16>,
    },
    Q8G128 {
        qweight: Vec<u32>,
        scales: Vec<u16>,
    },
    Mxfp4G32 {
        qweight: Vec<u32>,
        scales: Vec<u8>,
    },
    Nvfp4G16 {
        qweight: Vec<u32>,
        scales: Vec<u8>,
        global_scale: f32,
    },
}

/// Owned host-RAM quantized Dense linear weight matrix `[out_features, in_features]`
/// stored in canonical XeDeek tiled layout.
#[derive(Debug, Clone)]
pub struct HostLinearWeight {
    out_features: usize,
    in_features: usize,
    data: HostLinearData,
}

impl HostLinearWeight {
    fn from_validated(
        out_features: usize,
        in_features: usize,
        data: HostLinearData,
    ) -> Result<Self, EngineError> {
        let weight = Self {
            out_features,
            in_features,
            data,
        };
        weight.as_view().validate(out_features, in_features)?;
        Ok(weight)
    }

    /// Creates a `W4A16_G128` host linear weight after validating shape and buffer lengths.
    pub fn from_w4a16_g128(
        out_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u16>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            out_features,
            in_features,
            HostLinearData::W4A16G128 { qweight, scales },
        )
    }

    /// Creates a `W4A16_G32_ASYM` host linear weight after validating shape and buffer lengths.
    pub fn from_w4a16_g32_asym(
        out_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u16>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            out_features,
            in_features,
            HostLinearData::W4A16G32Asym { qweight, scales },
        )
    }

    /// Creates a `W3A16_G64` host linear weight after validating shape and buffer lengths.
    pub fn from_w3a16_g64(
        out_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u16>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            out_features,
            in_features,
            HostLinearData::W3A16G64 { qweight, scales },
        )
    }

    /// Creates a `Q8_0_G128` host linear weight after validating shape and buffer lengths.
    pub fn from_q8_g128(
        out_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u16>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            out_features,
            in_features,
            HostLinearData::Q8G128 { qweight, scales },
        )
    }

    /// Creates an `MXFP4_G32` host linear weight after validating shape and buffer lengths.
    pub fn from_mxfp4_g32(
        out_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u8>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            out_features,
            in_features,
            HostLinearData::Mxfp4G32 { qweight, scales },
        )
    }

    /// Creates an `NVFP4_G16` host linear weight after validating shape and buffer lengths.
    pub fn from_nvfp4_g16(
        out_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u8>,
        global_scale: f32,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            out_features,
            in_features,
            HostLinearData::Nvfp4G16 {
                qweight,
                scales,
                global_scale,
            },
        )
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
        self.as_view().format_name()
    }

    /// Total owned weight and scale bytes in host RAM.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.data {
            HostLinearData::W4A16G128 { qweight, scales }
            | HostLinearData::W4A16G32Asym { qweight, scales }
            | HostLinearData::W3A16G64 { qweight, scales }
            | HostLinearData::Q8G128 { qweight, scales } => {
                qweight.len() * core::mem::size_of::<u32>()
                    + scales.len() * core::mem::size_of::<u16>()
            }
            HostLinearData::Mxfp4G32 { qweight, scales }
            | HostLinearData::Nvfp4G16 {
                qweight, scales, ..
            } => qweight.len() * core::mem::size_of::<u32>() + scales.len(),
        }
    }

    /// Borrows this owned matrix as a zero-copy [`DenseMatrixView`].
    #[must_use]
    pub const fn as_view(&self) -> DenseMatrixView<'_> {
        match &self.data {
            HostLinearData::W4A16G128 { qweight, scales } => DenseMatrixView::W4A16G128 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostLinearData::W4A16G32Asym { qweight, scales } => DenseMatrixView::W4A16G32Asym {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostLinearData::W3A16G64 { qweight, scales } => DenseMatrixView::W3A16G64 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostLinearData::Q8G128 { qweight, scales } => DenseMatrixView::Q8G128 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostLinearData::Mxfp4G32 { qweight, scales } => DenseMatrixView::Mxfp4G32 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostLinearData::Nvfp4G16 {
                qweight,
                scales,
                global_scale,
            } => DenseMatrixView::Nvfp4G16 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
                global_scale: *global_scale,
            },
        }
    }
}

impl TryFrom<PackedLinear> for HostLinearWeight {
    type Error = EngineError;

    fn try_from(packed: PackedLinear) -> Result<Self, Self::Error> {
        match packed {
            PackedLinear::W4a16 { rows, cols, qw, sc } => Self::from_w4a16_g128(rows, cols, qw, sc),
            PackedLinear::W4a16G32Asym { rows, cols, qw, sc } => {
                Self::from_w4a16_g32_asym(rows, cols, qw, sc)
            }
            PackedLinear::Q8 { rows, cols, qw, sc } => Self::from_q8_g128(rows, cols, qw, sc),
            PackedLinear::Nvfp4 {
                rows,
                cols,
                qw,
                sc,
                global_scales,
            } => {
                let first = global_scales.first().copied().unwrap_or(1.0);
                if global_scales
                    .iter()
                    .any(|&s| s.to_bits() != first.to_bits())
                {
                    return Err(EngineError::InvalidInput(
                        "PackedLinear::Nvfp4 with multiple distinct global_scales requires a fused container such as HostGateUpWeight".into(),
                    ));
                }
                Self::from_nvfp4_g16(rows, cols, qw, sc, first)
            }
            PackedLinear::F16 { .. } => Err(EngineError::InvalidInput(
                "HostLinearWeight does not support unquantized PackedLinear::F16".into(),
            )),
        }
    }
}

#[derive(Debug, Clone)]
enum HostGateUpData {
    Standard {
        fmt: MoeWeightFormat,
        qweight: Vec<u32>,
        scales: Vec<u16>,
    },
    Mxfp4G32 {
        qweight: Vec<u32>,
        scales: Vec<u8>,
    },
    Nvfp4G16 {
        qweight: Vec<u32>,
        scales: Vec<u8>,
        gate_s2: f32,
        up_s2: f32,
    },
}

/// Owned host-RAM tile-interleaved `[2 * inter_features, in_features]` quantized Dense
/// `gate_up` projection weight.
#[derive(Debug, Clone)]
pub struct HostGateUpWeight {
    inter_features: usize,
    in_features: usize,
    data: HostGateUpData,
}

impl HostGateUpWeight {
    fn validate_parts(
        inter_features: usize,
        in_features: usize,
        data: &HostGateUpData,
    ) -> Result<(), EngineError> {
        if inter_features == 0 || !inter_features.is_multiple_of(TILE_N) {
            return Err(EngineError::InvalidInput(format!(
                "HostGateUpWeight inter_features ({inter_features}) must be > 0 and a multiple of {TILE_N}"
            )));
        }
        let two_inter = inter_features
            .checked_mul(2)
            .ok_or_else(|| EngineError::InvalidInput("2 * inter_features overflow".into()))?;
        let view = match data {
            HostGateUpData::Standard {
                fmt,
                qweight,
                scales,
            } => match fmt {
                MoeWeightFormat::W4A16G128 => DenseMatrixView::W4A16G128 { qweight, scales },
                MoeWeightFormat::W4A16G32Asym => DenseMatrixView::W4A16G32Asym { qweight, scales },
                MoeWeightFormat::W3A16G64 => DenseMatrixView::W3A16G64 { qweight, scales },
                MoeWeightFormat::Q8G128 => DenseMatrixView::Q8G128 { qweight, scales },
                MoeWeightFormat::Nvfp4G16 => {
                    return Err(EngineError::InvalidInput(
                        "use HostGateUpWeight::from_nvfp4_g16 for NVFP4_G16 gate_up weights".into(),
                    ));
                }
            },
            HostGateUpData::Mxfp4G32 { qweight, scales } => {
                DenseMatrixView::Mxfp4G32 { qweight, scales }
            }
            HostGateUpData::Nvfp4G16 {
                qweight,
                scales,
                gate_s2,
                up_s2,
            } => {
                if !gate_s2.is_finite() || !up_s2.is_finite() {
                    return Err(EngineError::InvalidInput(
                        "NVFP4 gate_s2 and up_s2 global scales must be finite".into(),
                    ));
                }
                DenseMatrixView::Nvfp4G16 {
                    qweight,
                    scales,
                    global_scale: 1.0,
                }
            }
        };
        view.validate(two_inter, in_features)?;
        Ok(())
    }

    fn from_validated(
        inter_features: usize,
        in_features: usize,
        data: HostGateUpData,
    ) -> Result<Self, EngineError> {
        Self::validate_parts(inter_features, in_features, &data)?;
        Ok(Self {
            inter_features,
            in_features,
            data,
        })
    }

    /// Creates an FP16-scale tile-interleaved `gate_up` weight (`W4A16_G128`, `W4A16_G32_ASYM`,
    /// `W3A16_G64`, or `Q8_0_G128`).
    pub fn from_standard(
        fmt: MoeWeightFormat,
        inter_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u16>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            inter_features,
            in_features,
            HostGateUpData::Standard {
                fmt,
                qweight,
                scales,
            },
        )
    }

    /// Creates a tile-interleaved `MXFP4_G32` `gate_up` weight.
    pub fn from_mxfp4_g32(
        inter_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u8>,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            inter_features,
            in_features,
            HostGateUpData::Mxfp4G32 { qweight, scales },
        )
    }

    /// Creates a tile-interleaved `NVFP4_G16` `gate_up` weight with distinct `(gate_s2, up_s2)` scales.
    pub fn from_nvfp4_g16(
        inter_features: usize,
        in_features: usize,
        qweight: Vec<u32>,
        scales: Vec<u8>,
        gate_s2: f32,
        up_s2: f32,
    ) -> Result<Self, EngineError> {
        Self::from_validated(
            inter_features,
            in_features,
            HostGateUpData::Nvfp4G16 {
                qweight,
                scales,
                gate_s2,
                up_s2,
            },
        )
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
        match &self.data {
            HostGateUpData::Standard {
                qweight, scales, ..
            } => {
                qweight.len() * core::mem::size_of::<u32>()
                    + scales.len() * core::mem::size_of::<u16>()
            }
            HostGateUpData::Mxfp4G32 { qweight, scales }
            | HostGateUpData::Nvfp4G16 {
                qweight, scales, ..
            } => qweight.len() * core::mem::size_of::<u32>() + scales.len(),
        }
    }

    /// Borrows this owned tile-interleaved `gate_up` matrix as a zero-copy [`DenseGateUpView`].
    #[must_use]
    pub const fn as_view(&self) -> DenseGateUpView<'_> {
        match &self.data {
            HostGateUpData::Standard {
                fmt,
                qweight,
                scales,
            } => DenseGateUpView::Standard {
                fmt: *fmt,
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostGateUpData::Mxfp4G32 { qweight, scales } => DenseGateUpView::Mxfp4G32 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
            },
            HostGateUpData::Nvfp4G16 {
                qweight,
                scales,
                gate_s2,
                up_s2,
            } => DenseGateUpView::Nvfp4G16 {
                qweight: qweight.as_slice(),
                scales: scales.as_slice(),
                gate_s2: *gate_s2,
                up_s2: *up_s2,
            },
        }
    }
}

impl TryFrom<PackedLinear> for HostGateUpWeight {
    type Error = EngineError;

    fn try_from(packed: PackedLinear) -> Result<Self, Self::Error> {
        let rows = packed.rows();
        if rows == 0 || !rows.is_multiple_of(2) {
            return Err(EngineError::InvalidInput(format!(
                "HostGateUpWeight requires even non-zero rows (2 * inter), got {rows}"
            )));
        }
        let inter = rows / 2;
        match packed {
            PackedLinear::W4a16 { cols, qw, sc, .. } => {
                Self::from_standard(MoeWeightFormat::W4A16G128, inter, cols, qw, sc)
            }
            PackedLinear::W4a16G32Asym { cols, qw, sc, .. } => {
                Self::from_standard(MoeWeightFormat::W4A16G32Asym, inter, cols, qw, sc)
            }
            PackedLinear::Q8 { cols, qw, sc, .. } => {
                Self::from_standard(MoeWeightFormat::Q8G128, inter, cols, qw, sc)
            }
            PackedLinear::Nvfp4 {
                cols,
                qw,
                sc,
                global_scales,
                ..
            } => {
                if global_scales.len() > 2 {
                    return Err(EngineError::InvalidInput(format!(
                        "HostGateUpWeight expects at most 2 NVFP4 global_scales, got {}",
                        global_scales.len()
                    )));
                }
                let gate_s2 = global_scales.first().copied().unwrap_or(1.0);
                let up_s2 = global_scales.get(1).copied().unwrap_or(gate_s2);
                Self::from_nvfp4_g16(inter, cols, qw, sc, gate_s2, up_s2)
            }
            PackedLinear::F16 { .. } => Err(EngineError::InvalidInput(
                "HostGateUpWeight does not support unquantized PackedLinear::F16".into(),
            )),
        }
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
        let hidden = self.hidden_size();
        let inter = self.inter_size();
        if self.norm_weight.len() != hidden {
            return Err(EngineError::InvalidInput(format!(
                "HostDenseMlpBlock norm_weight len {} != hidden_size {}",
                self.norm_weight.len(),
                hidden
            )));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(EngineError::InvalidInput(
                "HostDenseMlpBlock eps must be finite and >= 0".into(),
            ));
        }
        if !self.weight_offset.is_finite() {
            return Err(EngineError::InvalidInput(
                "HostDenseMlpBlock weight_offset must be finite".into(),
            ));
        }
        if !self.gate_cap.is_finite() || !self.up_cap.is_finite() {
            return Err(EngineError::InvalidInput(
                "HostDenseMlpBlock gate_cap and up_cap must be finite".into(),
            ));
        }
        if self.down.in_features() != inter || self.down.out_features() != hidden {
            return Err(EngineError::InvalidInput(format!(
                "HostDenseMlpBlock down shape [{}, {}] does not match [hidden={}, inter={}]",
                self.down.out_features(),
                self.down.in_features(),
                hidden,
                inter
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
        weight: &HostLinearWeight,
        x_f16: &[u16],
        num_tokens: usize,
        y_out_f32: &mut [f32],
    ) -> Result<(), EngineError> {
        self.engine.dense_linear_f32(
            weight.as_view(),
            x_f16,
            num_tokens,
            weight.out_features(),
            weight.in_features(),
            y_out_f32,
        )?;
        Ok(())
    }

    /// Executes a single-matrix Dense linear projection `Y_f16[M, N] = X_f16[M, K] * W^T`.
    pub fn linear_f16(
        self,
        weight: &HostLinearWeight,
        x_f16: &[u16],
        num_tokens: usize,
        y_out_f16: &mut [u16],
    ) -> Result<(), EngineError> {
        self.engine.dense_linear_f16(
            weight.as_view(),
            x_f16,
            num_tokens,
            weight.out_features(),
            weight.in_features(),
            y_out_f16,
        )?;
        Ok(())
    }

    /// Executes a fused tile-interleaved `gate_up` + (optional softcap) SwiGLU projection into FP32.
    pub fn gate_up_swiglu_f32(
        self,
        weight: &HostGateUpWeight,
        x_f16: &[u16],
        num_tokens: usize,
        gate_cap: f32,
        up_cap: f32,
        y_out_f32: &mut [f32],
    ) -> Result<(), EngineError> {
        self.engine.dense_gate_up_swiglu_f32(
            weight.as_view(),
            x_f16,
            num_tokens,
            weight.inter_features(),
            weight.in_features(),
            gate_cap,
            up_cap,
            y_out_f32,
        )?;
        Ok(())
    }

    /// Executes a fused tile-interleaved `gate_up` + (optional softcap) SwiGLU projection into FP16.
    pub fn gate_up_swiglu_f16(
        self,
        weight: &HostGateUpWeight,
        x_f16: &[u16],
        num_tokens: usize,
        gate_cap: f32,
        up_cap: f32,
        y_out_f16: &mut [u16],
    ) -> Result<(), EngineError> {
        self.engine.dense_gate_up_swiglu_f16(
            weight.as_view(),
            x_f16,
            num_tokens,
            weight.inter_features(),
            weight.in_features(),
            gate_cap,
            up_cap,
            y_out_f16,
        )?;
        Ok(())
    }

    /// Executes batched FP16 RMSNorm across `num_tokens` rows of width `hidden`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors xedeek_cpu::rms_norm_rows_f16 zero-allocation slice ABI"
    )]
    pub fn rms_norm_rows_f16(
        self,
        x_f16: &[u16],
        weight_f32: &[f32],
        num_tokens: usize,
        hidden: usize,
        eps: f32,
        weight_offset: f32,
        out_f16: &mut [u16],
    ) -> Result<(), EngineError> {
        cpu_rms_norm_rows_f16(
            self.engine.active_isa(),
            x_f16,
            weight_f32,
            num_tokens,
            hidden,
            eps,
            weight_offset,
            out_f16,
        )?;
        Ok(())
    }

    /// Executes a full Dense MLP residual block `h <- h + down(swiglu(gate_up(rms_norm(h))))`
    /// completely on CPU for `num_tokens >= 1` tokens (no-op after validation when `num_tokens == 0`).
    pub fn eval_mlp_residual_f16(
        self,
        block: &HostDenseMlpBlock,
        residual_f16: &mut [u16],
        num_tokens: usize,
    ) -> Result<(), EngineError> {
        block.validate()?;
        let hidden = block.hidden_size();
        let inter = block.inter_size();
        let total_hidden = num_tokens
            .checked_mul(hidden)
            .ok_or_else(|| EngineError::InvalidInput("num_tokens * hidden overflow".into()))?;
        if residual_f16.len() < total_hidden {
            return Err(EngineError::InvalidInput(format!(
                "residual_f16 len {} < expected {}",
                residual_f16.len(),
                total_hidden
            )));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        let total_inter = num_tokens
            .checked_mul(inter)
            .ok_or_else(|| EngineError::InvalidInput("num_tokens * inter overflow".into()))?;

        let mut norm_f16 = vec![0u16; total_hidden];
        self.rms_norm_rows_f16(
            &residual_f16[..total_hidden],
            &block.norm_weight,
            num_tokens,
            hidden,
            block.eps,
            block.weight_offset,
            &mut norm_f16,
        )?;

        let mut mid_f16 = vec![0u16; total_inter];
        self.gate_up_swiglu_f16(
            &block.gate_up,
            &norm_f16,
            num_tokens,
            block.gate_cap,
            block.up_cap,
            &mut mid_f16,
        )?;

        let mut down_f32 = vec![0.0f32; total_hidden];
        self.linear_f32(&block.down, &mid_f16, num_tokens, &mut down_f32)?;

        for (res_bits, &delta) in residual_f16[..total_hidden].iter_mut().zip(down_f32.iter()) {
            *res_bits = f32_to_f16_bits(f16_bits_to_f32(*res_bits) + delta);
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
        let mut out = Vec::with_capacity(len);
        let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn synth_f16(len: usize, seed: usize, scale: f32) -> Vec<u16> {
        synth_f32(len, seed, scale)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect()
    }

    fn cosine_similarity_f64(a: &[f64], b: &[f64]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn f32_to_f64_vec(xs: &[f32]) -> Vec<f64> {
        xs.iter().map(|&v| f64::from(v)).collect()
    }

    fn f16_to_f64_vec(xs: &[u16]) -> Vec<f64> {
        xs.iter()
            .map(|&bits| f64::from(f16_bits_to_f32(bits)))
            .collect()
    }

    fn interleave_w4a16_tiles(
        g_qw: &[u32],
        g_sc: &[u16],
        u_qw: &[u32],
        u_sc: &[u16],
        inter: usize,
        hidden: usize,
    ) -> (Vec<u32>, Vec<u16>) {
        let num_tiles = inter / TILE_N;
        let qw_stride = MoeWeightFormat::W4A16G128.qweight_tile_u32_stride(hidden);
        let sc_stride = MoeWeightFormat::W4A16G128.scale_tile_f16_stride(hidden);
        let mut qw = Vec::with_capacity(g_qw.len() + u_qw.len());
        let mut sc = Vec::with_capacity(g_sc.len() + u_sc.len());
        for t in 0..num_tiles {
            qw.extend_from_slice(&g_qw[t * qw_stride..(t + 1) * qw_stride]);
            qw.extend_from_slice(&u_qw[t * qw_stride..(t + 1) * qw_stride]);
            sc.extend_from_slice(&g_sc[t * sc_stride..(t + 1) * sc_stride]);
            sc.extend_from_slice(&u_sc[t * sc_stride..(t + 1) * sc_stride]);
        }
        (qw, sc)
    }

    fn ref_mlp_residual_fp64(
        x_f16: &[u16],
        norm_w: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        (m, hidden, inter): (usize, usize, usize),
        (eps, weight_offset, gate_cap, up_cap): (f32, f32, f32, f32),
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; m * hidden];
        for tok in 0..m {
            let x_row: Vec<f64> = x_f16[tok * hidden..(tok + 1) * hidden]
                .iter()
                .map(|&b| f64::from(f16_bits_to_f32(b)))
                .collect();
            let mean_sq = x_row.iter().map(|v| v * v).sum::<f64>() / (hidden as f64);
            let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            let norm_row: Vec<f64> = x_row
                .iter()
                .zip(norm_w.iter())
                .map(|(&x, &w)| x * inv_rms * (f64::from(w) + f64::from(weight_offset)))
                .collect();

            let mut mid = vec![0.0f64; inter];
            for i in 0..inter {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for k in 0..hidden {
                    g += norm_row[k] * f64::from(w_gate[i * hidden + k]);
                    u += norm_row[k] * f64::from(w_up[i * hidden + k]);
                }
                if gate_cap > 0.0 {
                    let cap = f64::from(gate_cap);
                    g = (g / cap).tanh() * cap;
                }
                if up_cap > 0.0 {
                    let cap = f64::from(up_cap);
                    u = (u / cap).tanh() * cap;
                }
                let silu_g = g / (1.0 + (-g).exp());
                mid[i] = silu_g * u;
            }

            for h in 0..hidden {
                let mut acc = 0.0f64;
                for i in 0..inter {
                    acc += mid[i] * f64::from(w_down[h * inter + i]);
                }
                out[tok * hidden + h] = x_row[h] + acc;
            }
        }
        out
    }

    fn verify_linear_parity(
        offload: CpuDenseOffload<'_>,
        weight: &HostLinearWeight,
        x_f16: &[u16],
        m: usize,
        ref_f32: &[f32],
    ) {
        let n = weight.out_features();
        let mut y_f32 = vec![0.0f32; m * n];
        let mut y_f16 = vec![0u16; m * n];
        offload
            .linear_f32(weight, x_f16, m, &mut y_f32)
            .expect("linear_f32");
        offload
            .linear_f16(weight, x_f16, m, &mut y_f16)
            .expect("linear_f16");
        let ref_f64 = f32_to_f64_vec(ref_f32);
        let cos_f32 = cosine_similarity_f64(&f32_to_f64_vec(&y_f32), &ref_f64);
        let cos_f16 = cosine_similarity_f64(&f16_to_f64_vec(&y_f16), &ref_f64);
        assert!(
            cos_f32 >= 0.9999,
            "{} linear_f32 M={m} cos_sim={cos_f32}",
            weight.format_name()
        );
        assert!(
            cos_f16 >= 0.9999,
            "{} linear_f16 M={m} cos_sim={cos_f16}",
            weight.format_name()
        );
    }

    fn view_qweight_ptr(view: DenseMatrixView<'_>) -> *const u32 {
        match view {
            DenseMatrixView::W4A16G128 { qweight, .. }
            | DenseMatrixView::W4A16G32Asym { qweight, .. }
            | DenseMatrixView::W3A16G64 { qweight, .. }
            | DenseMatrixView::Q8G128 { qweight, .. }
            | DenseMatrixView::Mxfp4G32 { qweight, .. }
            | DenseMatrixView::Nvfp4G16 { qweight, .. } => qweight.as_ptr(),
        }
    }

    #[test]
    fn packed_linear_conversion_and_format_constructors() {
        let (n, k) = (32usize, 128usize);
        let src = synth_f32(n * k, 11, 0.5);

        let (w4_qw, w4_sc) = quantize_pack_w4a16_g128(&src, n, k).expect("w4 pack");
        let w4_ptr = w4_qw.as_ptr();
        let w4 = HostLinearWeight::try_from(PackedLinear::W4a16 {
            rows: n,
            cols: k,
            qw: w4_qw,
            sc: w4_sc,
        })
        .expect("w4 try_from");
        assert_eq!(w4.out_features(), n);
        assert_eq!(w4.in_features(), k);
        assert_eq!(w4.format_name(), "W4A16_G128");
        assert!(w4.byte_len() > 0);
        assert_eq!(view_qweight_ptr(w4.as_view()), w4_ptr);

        let (asym_qw, asym_sc) = quantize_pack_w4a16_g32_asym(&src, n, k).expect("asym pack");
        let asym = HostLinearWeight::try_from(PackedLinear::W4a16G32Asym {
            rows: n,
            cols: k,
            qw: asym_qw,
            sc: asym_sc,
        })
        .expect("asym try_from");
        assert_eq!(asym.format_name(), "W4A16_G32_ASYM");

        let (q8_qw, q8_sc) = quantize_pack_q8_g128(&src, n, k).expect("q8 pack");
        let q8 = HostLinearWeight::try_from(PackedLinear::Q8 {
            rows: n,
            cols: k,
            qw: q8_qw,
            sc: q8_sc,
        })
        .expect("q8 try_from");
        assert_eq!(q8.format_name(), "Q8_0_G128");

        let (nv_qw, nv_sc, nv_gs) = quantize_pack_nvfp4_g16(&src, n, k).expect("nvfp4 pack");
        let nv = HostLinearWeight::try_from(PackedLinear::Nvfp4 {
            rows: n,
            cols: k,
            qw: nv_qw.clone(),
            sc: nv_sc.clone(),
            global_scales: vec![nv_gs],
        })
        .expect("nvfp4 try_from");
        assert_eq!(nv.format_name(), "NVFP4_G16");

        let mut w3_qw = vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)];
        let mut w3_sc = vec![0u16; W3A16G64Spec::scales_f16_count(n, k)];
        quantize_pack_w3a16_g64(&src, n, k, &mut w3_qw, &mut w3_sc).expect("w3 pack");
        let w3 = HostLinearWeight::from_w3a16_g64(n, k, w3_qw, w3_sc).expect("w3 ctor");
        assert_eq!(w3.format_name(), "W3A16_G64");

        let hf_blocks = vec![0x21u8; n * (k / 2)];
        let hf_scales = vec![127u8; n * (k / 32)];
        let (mx_qw, mx_sc) = pack_mxfp4_from_hf_blocks(&hf_blocks, &hf_scales, n, k).expect("mx");
        let mx = HostLinearWeight::from_mxfp4_g32(n, k, mx_qw, mx_sc).expect("mx ctor");
        assert_eq!(mx.format_name(), "MXFP4_G32");

        let f16_err = HostLinearWeight::try_from(PackedLinear::F16 {
            rows: n,
            cols: k,
            weights: vec![0u8; n * k * 2],
        });
        assert!(f16_err.is_err());

        let multi_scale_err = HostLinearWeight::try_from(PackedLinear::Nvfp4 {
            rows: n,
            cols: k,
            qw: nv_qw,
            sc: nv_sc,
            global_scales: vec![nv_gs, nv_gs * 2.0],
        });
        assert!(multi_scale_err.is_err());
    }

    #[test]
    fn linear_f32_and_f16_match_reference_across_formats() {
        let engine = CpuMoeEngine::try_new(2).expect("cpu engine");
        let offload = CpuDenseOffload::new(&engine);
        let (n, k) = (32usize, 128usize);
        let w_src = synth_f32(n * k, 23, 0.4);
        let x_m1 = synth_f16(k, 31, 0.8);
        let x_m3 = synth_f16(3 * k, 37, 0.8);

        let (w4_qw, w4_sc) = quantize_pack_w4a16_g128(&w_src, n, k).expect("w4");
        let ref_w4_m1 = ref_gemm_w4a16_g128(&x_m1, &w4_qw, &w4_sc, 1, n, k).expect("ref w4 m1");
        let ref_w4_m3 = ref_gemm_w4a16_g128(&x_m3, &w4_qw, &w4_sc, 3, n, k).expect("ref w4 m3");
        let w4 = HostLinearWeight::try_from(PackedLinear::W4a16 {
            rows: n,
            cols: k,
            qw: w4_qw,
            sc: w4_sc,
        })
        .expect("w4 host");
        verify_linear_parity(offload, &w4, &x_m1, 1, &ref_w4_m1);
        verify_linear_parity(offload, &w4, &x_m3, 3, &ref_w4_m3);

        let (q8_qw, q8_sc) = quantize_pack_q8_g128(&w_src, n, k).expect("q8");
        let ref_q8_m1 = ref_gemm_q8_g128(&x_m1, &q8_qw, &q8_sc, 1, n, k).expect("ref q8 m1");
        let ref_q8_m3 = ref_gemm_q8_g128(&x_m3, &q8_qw, &q8_sc, 3, n, k).expect("ref q8 m3");
        let q8 = HostLinearWeight::try_from(PackedLinear::Q8 {
            rows: n,
            cols: k,
            qw: q8_qw,
            sc: q8_sc,
        })
        .expect("q8 host");
        verify_linear_parity(offload, &q8, &x_m1, 1, &ref_q8_m1);
        verify_linear_parity(offload, &q8, &x_m3, 3, &ref_q8_m3);

        let (nv_qw, nv_sc, nv_gs) = quantize_pack_nvfp4_g16(&w_src, n, k).expect("nv");
        let ref_nv_m1 =
            ref_gemm_nvfp4_g16(&x_m1, &nv_qw, &nv_sc, nv_gs, 1, n, k).expect("ref nv m1");
        let ref_nv_m3 =
            ref_gemm_nvfp4_g16(&x_m3, &nv_qw, &nv_sc, nv_gs, 3, n, k).expect("ref nv m3");
        let nv = HostLinearWeight::try_from(PackedLinear::Nvfp4 {
            rows: n,
            cols: k,
            qw: nv_qw,
            sc: nv_sc,
            global_scales: vec![nv_gs],
        })
        .expect("nv host");
        verify_linear_parity(offload, &nv, &x_m1, 1, &ref_nv_m1);
        verify_linear_parity(offload, &nv, &x_m3, 3, &ref_nv_m3);
    }

    #[test]
    fn eval_mlp_residual_f16_w4a16_matches_fp64_reference() {
        let engine = CpuMoeEngine::try_new(2).expect("cpu engine");
        let offload = CpuDenseOffload::new(&engine);
        let (hidden, inter, m) = (128usize, 128usize, 3usize);
        let (eps, weight_offset, gate_cap, up_cap) = (1e-5f32, 0.0f32, 0.0f32, 0.0f32);

        let norm_weight = synth_f32(hidden, 41, 0.3)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let g_src = synth_f32(inter * hidden, 43, 0.25);
        let u_src = synth_f32(inter * hidden, 47, 0.25);
        let d_src = synth_f32(hidden * inter, 53, 0.25);

        let (g_qw, g_sc) = quantize_pack_w4a16_g128(&g_src, inter, hidden).expect("g pack");
        let (u_qw, u_sc) = quantize_pack_w4a16_g128(&u_src, inter, hidden).expect("u pack");
        let (d_qw, d_sc) = quantize_pack_w4a16_g128(&d_src, hidden, inter).expect("d pack");

        let w_gate = dequantize_unpack_w4a16_g128(&g_qw, &g_sc, inter, hidden).expect("g deq");
        let w_up = dequantize_unpack_w4a16_g128(&u_qw, &u_sc, inter, hidden).expect("u deq");
        let w_down = dequantize_unpack_w4a16_g128(&d_qw, &d_sc, hidden, inter).expect("d deq");

        let (gu_qw, gu_sc) = interleave_w4a16_tiles(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden);
        let gate_up = HostGateUpWeight::try_from(PackedLinear::W4a16 {
            rows: 2 * inter,
            cols: hidden,
            qw: gu_qw,
            sc: gu_sc,
        })
        .expect("gu host");
        let down = HostLinearWeight::try_from(PackedLinear::W4a16 {
            rows: hidden,
            cols: inter,
            qw: d_qw,
            sc: d_sc,
        })
        .expect("dn host");

        let block = HostDenseMlpBlock {
            norm_weight,
            eps,
            weight_offset,
            gate_up,
            down,
            gate_cap,
            up_cap,
        };
        let x_init = synth_f16(m * hidden, 59, 0.6);
        let ref_out = ref_mlp_residual_fp64(
            &x_init,
            &block.norm_weight,
            &w_gate,
            &w_up,
            &w_down,
            (m, hidden, inter),
            (eps, weight_offset, gate_cap, up_cap),
        );

        let mut actual = x_init.clone();
        offload
            .eval_mlp_residual_f16(&block, &mut actual, m)
            .expect("eval_mlp_residual_f16");
        let cos = cosine_similarity_f64(&f16_to_f64_vec(&actual), &ref_out);
        assert!(cos >= 0.9999, "W4A16 MLP residual cos_sim={cos}");

        let mut gu_f32 = vec![0.0f32; m * inter];
        let mut gu_f16 = vec![0u16; m * inter];
        offload
            .gate_up_swiglu_f32(&block.gate_up, &x_init, m, gate_cap, up_cap, &mut gu_f32)
            .expect("gate_up_swiglu_f32");
        offload
            .gate_up_swiglu_f16(&block.gate_up, &x_init, m, gate_cap, up_cap, &mut gu_f16)
            .expect("gate_up_swiglu_f16");
        let gu_cos = cosine_similarity_f64(&f32_to_f64_vec(&gu_f32), &f16_to_f64_vec(&gu_f16));
        assert!(
            gu_cos >= 0.9999,
            "gate_up_swiglu f32 vs f16 cos_sim={gu_cos}"
        );
    }

    #[test]
    fn eval_mlp_residual_f16_nvfp4_centered_softcap_matches_fp64_reference() {
        let engine = CpuMoeEngine::try_new(2).expect("cpu engine");
        let offload = CpuDenseOffload::new(&engine);
        let (hidden, inter, m) = (128usize, 64usize, 2usize);
        let (eps, weight_offset, gate_cap, up_cap) = (1e-6f32, 1.0f32, 7.0f32, 7.0f32);

        let norm_weight = synth_f32(hidden, 61, 0.2);
        let g_src = synth_f32(inter * hidden, 67, 0.25);
        let u_src = synth_f32(inter * hidden, 71, 0.25);
        let d_src = synth_f32(hidden * inter, 73, 0.25);

        let (g_qw, g_sc, g_s2) = quantize_pack_nvfp4_g16(&g_src, inter, hidden).expect("g nv");
        let (u_qw, u_sc, u_s2) = quantize_pack_nvfp4_g16(&u_src, inter, hidden).expect("u nv");
        let (d_qw, d_sc, d_s2) = quantize_pack_nvfp4_g16(&d_src, hidden, inter).expect("d nv");

        let w_gate =
            dequantize_unpack_nvfp4_g16(&g_qw, &g_sc, g_s2, inter, hidden).expect("g nv deq");
        let w_up =
            dequantize_unpack_nvfp4_g16(&u_qw, &u_sc, u_s2, inter, hidden).expect("u nv deq");
        let w_down =
            dequantize_unpack_nvfp4_g16(&d_qw, &d_sc, d_s2, hidden, inter).expect("d nv deq");

        let (gu_qw, gu_sc) =
            interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden).expect("interl");
        let gate_up = HostGateUpWeight::try_from(PackedLinear::Nvfp4 {
            rows: 2 * inter,
            cols: hidden,
            qw: gu_qw,
            sc: gu_sc,
            global_scales: vec![g_s2, u_s2],
        })
        .expect("gu nv host");
        let down = HostLinearWeight::try_from(PackedLinear::Nvfp4 {
            rows: hidden,
            cols: inter,
            qw: d_qw,
            sc: d_sc,
            global_scales: vec![d_s2],
        })
        .expect("dn nv host");

        let block = HostDenseMlpBlock {
            norm_weight,
            eps,
            weight_offset,
            gate_up,
            down,
            gate_cap,
            up_cap,
        };
        let x_init = synth_f16(m * hidden, 79, 0.5);
        let ref_out = ref_mlp_residual_fp64(
            &x_init,
            &block.norm_weight,
            &w_gate,
            &w_up,
            &w_down,
            (m, hidden, inter),
            (eps, weight_offset, gate_cap, up_cap),
        );

        let mut actual = x_init;
        offload
            .eval_mlp_residual_f16(&block, &mut actual, m)
            .expect("eval_mlp_residual_f16 nvfp4");
        let cos = cosine_similarity_f64(&f16_to_f64_vec(&actual), &ref_out);
        assert!(cos >= 0.9999, "NVFP4 MLP residual cos_sim={cos}");
    }

    #[test]
    fn mlp_block_validation_rejects_mismatched_shapes() {
        let engine = CpuMoeEngine::try_new(1).expect("cpu engine");
        let offload = CpuDenseOffload::new(&engine);
        let (hidden, inter) = (128usize, 128usize);
        let zeros_gu = vec![0.0f32; 2 * inter * hidden];
        let zeros_dn = vec![0.0f32; hidden * inter];

        let (gu_qw, gu_sc) = quantize_pack_w4a16_g128(&zeros_gu, 2 * inter, hidden).expect("gu");
        let (d_qw, d_sc) = quantize_pack_w4a16_g128(&zeros_dn, hidden, inter).expect("dn");

        let gate_up = HostGateUpWeight::from_standard(
            MoeWeightFormat::W4A16G128,
            inter,
            hidden,
            gu_qw,
            gu_sc,
        )
        .expect("gu host");
        let down = HostLinearWeight::from_w4a16_g128(hidden, inter, d_qw, d_sc).expect("dn host");

        let bad_norm = HostDenseMlpBlock {
            norm_weight: vec![1.0; hidden - 1],
            eps: 1e-5,
            weight_offset: 0.0,
            gate_up: gate_up.clone(),
            down: down.clone(),
            gate_cap: 0.0,
            up_cap: 0.0,
        };
        assert!(bad_norm.validate().is_err());

        let valid = HostDenseMlpBlock {
            norm_weight: vec![1.0; hidden],
            eps: 1e-5,
            weight_offset: 0.0,
            gate_up,
            down,
            gate_cap: 0.0,
            up_cap: 0.0,
        };
        let mut short_buf = vec![0u16; hidden - 1];
        assert!(offload
            .eval_mlp_residual_f16(&valid, &mut short_buf, 1)
            .is_err());
    }
}
