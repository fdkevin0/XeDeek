//! Shared expert views and per-format ISA dispatch policy for `xedeek-cpu`.

use std::sync::atomic::{AtomicU8, Ordering};

pub use xedeek_core::{MoeWeightFormat, QuantSpec, ScaleKind};
pub use xedeek_sys::{CpuIsa, CpuIsaChoice};

use crate::error::CpuMoeError;

/// Process-wide per-format CPU MoE ISA dispatch policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuMoeIsaPolicy {
    /// Preferred ISA for `W4A16_G128` cold-MoE kernels.
    pub w4a16: CpuIsaChoice,
    /// Preferred ISA for `W3A16_G64` cold-MoE kernels.
    pub w3a16: CpuIsaChoice,
}

const ISA_CHOICE_AUTO: u8 = 0;
const ISA_CHOICE_AVX512: u8 = 1;
const ISA_CHOICE_AVX2: u8 = 2;
const ISA_CHOICE_SCALAR: u8 = 3;
const ISA_CHOICE_AVX512_BF16: u8 = 4;

static POLICY_W4A16_ISA: AtomicU8 = AtomicU8::new(ISA_CHOICE_AUTO);
static POLICY_W3A16_ISA: AtomicU8 = AtomicU8::new(ISA_CHOICE_AUTO);

const fn encode_isa_choice(choice: CpuIsaChoice) -> u8 {
    match choice {
        CpuIsaChoice::Auto => ISA_CHOICE_AUTO,
        CpuIsaChoice::Fixed(CpuIsa::Avx512) => ISA_CHOICE_AVX512,
        CpuIsaChoice::Fixed(CpuIsa::Avx2) => ISA_CHOICE_AVX2,
        CpuIsaChoice::Fixed(CpuIsa::Scalar) => ISA_CHOICE_SCALAR,
        CpuIsaChoice::Fixed(CpuIsa::Avx512Bf16) => ISA_CHOICE_AVX512_BF16,
    }
}

const fn decode_isa_choice(raw: u8) -> CpuIsaChoice {
    match raw {
        ISA_CHOICE_AVX512 => CpuIsaChoice::Fixed(CpuIsa::Avx512),
        ISA_CHOICE_AVX2 => CpuIsaChoice::Fixed(CpuIsa::Avx2),
        ISA_CHOICE_SCALAR => CpuIsaChoice::Fixed(CpuIsa::Scalar),
        ISA_CHOICE_AVX512_BF16 => CpuIsaChoice::Fixed(CpuIsa::Avx512Bf16),
        _ => CpuIsaChoice::Auto,
    }
}

/// Sets the process-wide CPU MoE ISA dispatch policy for `W4A16_G128` and `W3A16_G64`.
///
/// Unsupported ISAs are safely clamped to the highest ISA supported by the host CPU
/// at dispatch time, and an explicit `XEDEEK_CPU_ISA` environment variable still takes
/// precedence when set.
pub fn set_cpu_moe_isa_policy(w4a16: CpuIsaChoice, w3a16: CpuIsaChoice) {
    POLICY_W4A16_ISA.store(encode_isa_choice(w4a16), Ordering::Release);
    POLICY_W3A16_ISA.store(encode_isa_choice(w3a16), Ordering::Release);
}

/// Returns the current process-wide CPU MoE ISA dispatch policy.
#[must_use]
pub fn cpu_moe_isa_policy() -> CpuMoeIsaPolicy {
    CpuMoeIsaPolicy {
        w4a16: decode_isa_choice(POLICY_W4A16_ISA.load(Ordering::Acquire)),
        w3a16: decode_isa_choice(POLICY_W3A16_ISA.load(Ordering::Acquire)),
    }
}

/// Resolves the active CPU MoE ISA for a specific weight format (`W4A16_G128` vs `W3A16_G64`).
///
/// Precedence:
/// 1. Explicit `XEDEEK_CPU_ISA=scalar|avx2|avx512|avx512_bf16` override (clamped to host support).
/// 2. Process-wide policy set via [`set_cpu_moe_isa_policy`] (clamped to host support).
/// 3. Highest ISA supported by the host (`AVX-512 BF16 -> AVX-512 -> AVX2 -> Scalar`).
#[must_use]
pub fn resolve_cpu_moe_isa_for(fmt: MoeWeightFormat) -> CpuIsa {
    if let Some(env_isa) = CpuIsa::from_env() {
        return env_isa;
    }
    let policy = cpu_moe_isa_policy();
    let choice = match fmt {
        MoeWeightFormat::W4A16G128 | MoeWeightFormat::W4A16G32Asym => policy.w4a16,
        MoeWeightFormat::W3A16G64 => policy.w3a16,
        MoeWeightFormat::Q8G128
        | MoeWeightFormat::Mxfp4G32
        | MoeWeightFormat::Nvfp4G16
        | MoeWeightFormat::Mxfp8G32
        | MoeWeightFormat::Fp8E4M3
        | MoeWeightFormat::Iq4Xs
        | MoeWeightFormat::Q3K
        | MoeWeightFormat::Iq3Xxs
        | MoeWeightFormat::Iq3S
        | MoeWeightFormat::Q2K
        | MoeWeightFormat::Q2_0
        | MoeWeightFormat::Iq2Xxs
        | MoeWeightFormat::Iq2Xs
        | MoeWeightFormat::Iq2S => CpuIsaChoice::Auto,
    };
    choice.resolve()
}

fn check_expert_slices(checks: [(&'static str, usize, usize); 4]) -> Result<(), CpuMoeError> {
    for (what, expected, actual) in checks {
        if actual < expected {
            return Err(CpuMoeError::BufferLengthMismatch {
                what,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

/// Non-owning borrowed view of one MoE expert's quantized weights in DDR5 RAM.
#[derive(Debug, Clone, Copy)]
pub struct CpuExpertView<'a> {
    /// Tile-interleaved `[2 * inter, hidden]` `gate_up` quantized words.
    pub gate_up_qw: &'a [u32],
    /// Tile-interleaved `[2 * inter, hidden]` `gate_up` FP16 scales.
    pub gate_up_sc: &'a [u16],
    /// Standard `[hidden, inter]` `down` quantized words.
    pub down_qw: &'a [u32],
    /// Standard `[hidden, inter]` `down` FP16 scales.
    pub down_sc: &'a [u16],
}

impl CpuExpertView<'_> {
    /// Validates that all four backing slices match the expected sizes for `(hidden, inter)`.
    pub fn validate(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        hidden: usize,
        inter: usize,
    ) -> Result<(), CpuMoeError> {
        check_expert_slices([
            (
                "gate_up_qw",
                gu_fmt.qweight_u32_count(2 * inter, hidden),
                self.gate_up_qw.len(),
            ),
            (
                "gate_up_sc",
                gu_fmt.scale_f16_count(2 * inter, hidden),
                self.gate_up_sc.len(),
            ),
            (
                "down_qw",
                dn_fmt.qweight_u32_count(hidden, inter),
                self.down_qw.len(),
            ),
            (
                "down_sc",
                dn_fmt.scale_f16_count(hidden, inter),
                self.down_sc.len(),
            ),
        ])
    }

    /// Validates slice lengths for a non-gated (`[inter, hidden]` up + `[hidden, inter]` down) expert.
    pub fn validate_non_gated(
        &self,
        up_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        hidden: usize,
        inter: usize,
    ) -> Result<(), CpuMoeError> {
        check_expert_slices([
            (
                "up_qw",
                up_fmt.qweight_u32_count(inter, hidden),
                self.gate_up_qw.len(),
            ),
            (
                "up_sc",
                up_fmt.scale_f16_count(inter, hidden),
                self.gate_up_sc.len(),
            ),
            (
                "down_qw",
                dn_fmt.qweight_u32_count(hidden, inter),
                self.down_qw.len(),
            ),
            (
                "down_sc",
                dn_fmt.scale_f16_count(hidden, inter),
                self.down_sc.len(),
            ),
        ])
    }
}

/// One cold expert grouped across `1..=8` tokens for microbatch / verify.
/// Each row accumulates in group order. Split an expert into separate
/// groups when two rows require conflicting route orders.
#[derive(Debug, Clone, Copy)]
pub struct CpuExpertBatchGroup<'a> {
    /// Borrowed quantized expert weights.
    pub expert: CpuExpertView<'a>,
    /// Active token count in `[0, 8]`.
    pub num_tokens: usize,
    /// Token indices into `x_f16[num_tokens, hidden]` and `y_out[num_tokens, hidden]`.
    pub token_indices: [usize; 8],
    /// Routing weights aligned with `token_indices[..num_tokens]`.
    pub route_weights: [f32; 8],
}

/// One unique cold expert grouped across an arbitrary prefill chunk (`M >= 1`).
#[derive(Debug, Clone, Copy)]
pub struct CpuExpertPrefillGroup<'a> {
    /// Borrowed quantized expert weights.
    pub expert: CpuExpertView<'a>,
    /// Token indices routed to this expert.
    pub token_indices: &'a [usize],
    /// Routing weights aligned with `token_indices`.
    pub route_weights: &'a [f32],
}

/// Non-owning borrowed view of one `MXFP4_G32` non-gated (`w1` + `w2`) expert in host RAM.
#[derive(Debug, Clone, Copy)]
pub struct Mxfp4Relu2ExpertView<'a> {
    /// Tiled `w1` (`[inter, latent]`) `MXFP4_G32` words.
    pub w1_qw: &'a [u32],
    /// Tiled `w1` (`[inter, latent / 32]`) `UE8M0` scales.
    pub w1_sc: &'a [u8],
    /// Tiled `w2` (`[latent, inter]`) `MXFP4_G32` words.
    pub w2_qw: &'a [u32],
    /// Tiled `w2` (`[latent, inter / 32]`) `UE8M0` scales.
    pub w2_sc: &'a [u8],
}

impl Mxfp4Relu2ExpertView<'_> {
    /// Validates that all four slices match canonical `MXFP4_G32` lengths for `(latent, inter)`.
    pub fn validate(&self, latent: usize, inter: usize) -> Result<(), CpuMoeError> {
        let spec = QuantSpec::MXFP4_G32;
        check_expert_slices([
            (
                "w1_qw",
                spec.qweight_u32_count(inter, latent),
                self.w1_qw.len(),
            ),
            (
                "w1_sc",
                spec.scale_u8_count(inter, latent),
                self.w1_sc.len(),
            ),
            (
                "w2_qw",
                spec.qweight_u32_count(latent, inter),
                self.w2_qw.len(),
            ),
            (
                "w2_sc",
                spec.scale_u8_count(latent, inter),
                self.w2_sc.len(),
            ),
        ])
    }
}

/// One unique cold `MXFP4_G32` non-gated expert grouped across arbitrary tokens (`M >= 1`).
#[derive(Debug, Clone, Copy)]
pub struct Mxfp4Relu2Group<'a> {
    /// Borrowed `MXFP4_G32` expert weights.
    pub expert: Mxfp4Relu2ExpertView<'a>,
    /// Token indices into `x_f16[num_tokens, latent]` and `y_out_f16[num_tokens, latent]`.
    pub token_indices: &'a [usize],
    /// Routing weights aligned with `token_indices`.
    pub route_weights: &'a [f32],
}

/// Non-owning borrowed view of one `NVFP4_G16` SwiGLU expert in host RAM.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4ExpertView<'a> {
    /// Tile-interleaved `[2 * inter, hidden]` `gate_up` `NVFP4_G16` words.
    pub gate_up_qw: &'a [u32],
    /// Tile-interleaved `[2 * inter, hidden / 16]` `FP8_E4M3FN` group scales.
    pub gate_up_sc: &'a [u8],
    /// Per-tensor FP32 global scale for the `gate` projection.
    pub gate_s2: f32,
    /// Per-tensor FP32 global scale for the `up` projection.
    pub up_s2: f32,
    /// Tiled `[hidden, inter]` `down` `NVFP4_G16` words.
    pub down_qw: &'a [u32],
    /// Tiled `[hidden, inter / 16]` `FP8_E4M3FN` group scales.
    pub down_sc: &'a [u8],
    /// Per-tensor FP32 global scale for the `down` projection.
    pub down_s2: f32,
}

impl Nvfp4ExpertView<'_> {
    /// Validates all backing slice lengths and finiteness of global scales for `(hidden, inter)`.
    pub fn validate(&self, hidden: usize, inter: usize) -> Result<(), CpuMoeError> {
        if !self.gate_s2.is_finite() || !self.up_s2.is_finite() || !self.down_s2.is_finite() {
            return Err(CpuMoeError::InvalidArgument(
                "NVFP4 global scales must be finite",
            ));
        }
        let two_inter = inter
            .checked_mul(2)
            .ok_or(CpuMoeError::InvalidArgument("2 * inter overflow"))?;
        let spec = QuantSpec::NVFP4_G16;
        check_expert_slices([
            (
                "gate_up_qw",
                spec.qweight_u32_count(two_inter, hidden),
                self.gate_up_qw.len(),
            ),
            (
                "gate_up_sc",
                spec.scale_u8_count(two_inter, hidden),
                self.gate_up_sc.len(),
            ),
            (
                "down_qw",
                spec.qweight_u32_count(hidden, inter),
                self.down_qw.len(),
            ),
            (
                "down_sc",
                spec.scale_u8_count(hidden, inter),
                self.down_sc.len(),
            ),
        ])
    }
}

/// One unique cold `NVFP4_G16` SwiGLU expert grouped across arbitrary tokens (`M >= 1`).
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4ExpertGroup<'a> {
    /// Borrowed `NVFP4_G16` expert weights.
    pub expert: Nvfp4ExpertView<'a>,
    /// Token indices into `x_f16[num_tokens, hidden]` and `y_out_f16[num_tokens, hidden]`.
    pub token_indices: &'a [usize],
    /// Routing weights aligned with `token_indices`.
    pub route_weights: &'a [f32],
}

/// Non-owning borrowed view of one low-bit (or mixed-layer RCO) SwiGLU expert in host RAM.
#[derive(Debug, Clone, Copy)]
pub struct LowBitExpertView<'a> {
    /// Tile-interleaved `[2 * inter, hidden]` `gate_up` quantized `u32` words.
    pub gate_up_qw: &'a [u32],
    /// Tile-interleaved `[2 * inter, hidden]` `gate_up` raw scale bytes.
    pub gate_up_sc: &'a [u8],
    /// Standard `[hidden, inter]` `down` quantized `u32` words.
    pub down_qw: &'a [u32],
    /// Standard `[hidden, inter]` `down` raw scale bytes.
    pub down_sc: &'a [u8],
}

impl LowBitExpertView<'_> {
    /// Validates all backing slice lengths against `(gu_fmt, dn_fmt, hidden, inter)`.
    pub fn validate(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        hidden: usize,
        inter: usize,
    ) -> Result<(), CpuMoeError> {
        let two_inter = inter
            .checked_mul(2)
            .ok_or(CpuMoeError::InvalidArgument("2 * inter overflow"))?;
        check_expert_slices([
            (
                "gate_up_qw",
                gu_fmt.qweight_u32_count(two_inter, hidden),
                self.gate_up_qw.len(),
            ),
            (
                "gate_up_sc",
                gu_fmt.scale_byte_count(two_inter, hidden),
                self.gate_up_sc.len(),
            ),
            (
                "down_qw",
                dn_fmt.qweight_u32_count(hidden, inter),
                self.down_qw.len(),
            ),
            (
                "down_sc",
                dn_fmt.scale_byte_count(hidden, inter),
                self.down_sc.len(),
            ),
        ])
    }
}

/// One unique cold low-bit SwiGLU expert grouped across arbitrary tokens (`M >= 1`).
#[derive(Debug, Clone, Copy)]
pub struct LowBitExpertGroup<'a> {
    /// Borrowed expert weights.
    pub expert: LowBitExpertView<'a>,
    /// Token indices into `x_f16[num_tokens, hidden]` and `y_out_f16[num_tokens, hidden]`.
    pub token_indices: &'a [usize],
    /// Routing weights aligned with `token_indices`.
    pub route_weights: &'a [f32],
}

/// Non-owning borrowed view of one non-gated squared-ReLU (`up_proj` + `down_proj`) expert in host RAM.
///
/// Supports uniform and mixed `(up_fmt, dn_fmt)` pairings (`W4A16G32Asym`, `Mxfp4G32`, `Nvfp4G16`,
/// `W3A16G64`, and low-bit GGUF formats) including `K = 1856` (`% 64 == 0`, `% 32 == 0`).
#[derive(Debug, Clone, Copy)]
pub struct Relu2ExpertView<'a> {
    /// Tiled `[inter, hidden]` `up_proj` quantized `u32` words.
    pub up_qw: &'a [u32],
    /// Tiled `[inter, hidden]` `up_proj` raw scale bytes.
    pub up_sc: &'a [u8],
    /// Per-tensor FP32 global scale for `up_proj` (`1.0` for non-NVFP4 formats).
    pub up_s2: f32,
    /// Tiled `[hidden, inter]` `down_proj` quantized `u32` words.
    pub down_qw: &'a [u32],
    /// Tiled `[hidden, inter]` `down_proj` raw scale bytes.
    pub down_sc: &'a [u8],
    /// Per-tensor FP32 global scale for `down_proj` (`1.0` for non-NVFP4 formats).
    pub down_s2: f32,
}

impl Relu2ExpertView<'_> {
    /// Validates backing slice lengths and global scales for `(up_fmt, dn_fmt, hidden, inter)`.
    pub fn validate(
        &self,
        up_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        hidden: usize,
        inter: usize,
    ) -> Result<(), CpuMoeError> {
        if !self.up_s2.is_finite() || !self.down_s2.is_finite() {
            return Err(CpuMoeError::InvalidArgument(
                "Relu2 expert global scales must be finite",
            ));
        }
        check_expert_slices([
            (
                "up_qw",
                up_fmt.qweight_u32_count(inter, hidden),
                self.up_qw.len(),
            ),
            (
                "up_sc",
                up_fmt.scale_byte_count(inter, hidden),
                self.up_sc.len(),
            ),
            (
                "down_qw",
                dn_fmt.qweight_u32_count(hidden, inter),
                self.down_qw.len(),
            ),
            (
                "down_sc",
                dn_fmt.scale_byte_count(hidden, inter),
                self.down_sc.len(),
            ),
        ])
    }
}

/// One unique cold non-gated squared-ReLU expert grouped across arbitrary tokens (`M >= 1`).
#[derive(Debug, Clone, Copy)]
pub struct Relu2ExpertGroup<'a> {
    /// Borrowed expert weights.
    pub expert: Relu2ExpertView<'a>,
    /// Token indices into `x_f16[num_tokens, hidden]` and `y_out_f16[num_tokens, hidden]`.
    pub token_indices: &'a [usize],
    /// Routing weights aligned with `token_indices`.
    pub route_weights: &'a [f32],
}
