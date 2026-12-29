//! Shared types and ISA detection for `xedeek-cpu-moe`.

use std::sync::atomic::{AtomicU8, Ordering};

use xedeek_core::quant::nvfp4::{validate_nvfp4_shape, Nvfp4G16Spec};
use xedeek_core::quant::q8::{validate_q8_g128_shape, Q8G128Spec};
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::quant::w4a16_g32_asym::W4A16G32AsymSpec;
pub use xedeek_sys::CpuIsaChoice;

use crate::error::CpuMoeError;

/// Weight quantization format for an expert or dense projection matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeWeightFormat {
    /// 4-bit symmetric per-group-128 tiled layout (`W4A16_G128`).
    W4A16G128,
    /// 4-bit asymmetric unsigned per-group-32 tiled layout (`W4A16_G32_ASYM`).
    W4A16G32Asym,
    /// 3-bit 2+1 split-plane per-group-64 tiled layout (`W3A16_G64`).
    W3A16G64,
    /// 8-bit symmetric per-group-128 tiled layout (`Q8_0_G128`).
    Q8G128,
    /// 4-bit E2M1 + per-16 FP8 E4M3FN scales + FP32 global scale tiled layout (`NVFP4_G16`).
    Nvfp4G16,
}

impl MoeWeightFormat {
    /// Group size along `K` (`128` for W4A16_G128/Q8_0, `32` for W4A16_G32_ASYM, `64` for W3A16_G64, `16` for NVFP4_G16).
    #[must_use]
    pub const fn group_size(self) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::GROUP_SIZE,
            Self::W4A16G32Asym => W4A16G32AsymSpec::GROUP_SIZE,
            Self::W3A16G64 => W3A16G64Spec::GROUP_SIZE,
            Self::Q8G128 => Q8G128Spec::GROUP_SIZE,
            Self::Nvfp4G16 => Nvfp4G16Spec::GROUP_SIZE,
        }
    }

    /// Precomputed per-group activation sum multiplier (`-8.0` for W4A16_G128, `+1.0` for
    /// `W4A16_G32_ASYM` `x_sum`, `-4.0` for W3A16_G64, `0.0` for signed symmetric `Q8G128`/`Nvfp4G16`).
    #[must_use]
    pub const fn bias_scale(self) -> f32 {
        match self {
            Self::W4A16G128 => -8.0,
            Self::W4A16G32Asym => 1.0,
            Self::W3A16G64 => -4.0,
            Self::Q8G128 | Self::Nvfp4G16 => 0.0,
        }
    }

    /// `u32` words per `(n_tile, k_group)` block (`256` W4A16_G128, `64` W4A16_G32_ASYM, `96` W3A16_G64, `512` Q8G128, `32` NVFP4_G16).
    #[must_use]
    pub const fn u32_per_tile_group(self) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N,
            Self::W4A16G32Asym => W4A16G32AsymSpec::U32_PER_TILE_GROUP,
            Self::W3A16G64 => W3A16G64Spec::U32_PER_TILE_GROUP,
            Self::Q8G128 => Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N,
            Self::Nvfp4G16 => Nvfp4G16Spec::SUBS_PER_GROUP * Nvfp4G16Spec::TILE_N,
        }
    }

    /// `u16` (`f16`) scale elements per `(n_tile, k_group)` (`16` for symmetric FP16-scale formats,
    /// `32` for `W4A16_G32_ASYM`, `0` for `Nvfp4G16` which uses `u8` FP8 E4M3FN scales).
    #[must_use]
    pub const fn sc_u16_per_tile_group(self) -> usize {
        match self {
            Self::W4A16G128 | Self::W3A16G64 | Self::Q8G128 => 16,
            Self::W4A16G32Asym => W4A16G32AsymSpec::SCALE_MIN_F16_PER_TILE_GROUP,
            Self::Nvfp4G16 => 0,
        }
    }

    /// Per-`N`-tile `u32` stride in `qweight` for reduction width `k`.
    #[must_use]
    pub const fn qweight_tile_u32_stride(self, k: usize) -> usize {
        match self {
            Self::W4A16G32Asym => W4A16G32AsymSpec::qweight_tile_u32_stride(k),
            Self::W4A16G128 | Self::W3A16G64 | Self::Q8G128 | Self::Nvfp4G16 => {
                (k / self.group_size()) * self.u32_per_tile_group()
            }
        }
    }

    /// Per-`N`-tile `u16` (`f16`) stride in `scales`/`scale_min` for reduction width `k`.
    #[must_use]
    pub const fn scale_tile_f16_stride(self, k: usize) -> usize {
        match self {
            Self::W4A16G32Asym => W4A16G32AsymSpec::scale_min_tile_f16_stride(k),
            Self::W4A16G128 | Self::W3A16G64 | Self::Q8G128 => {
                (k / self.group_size()) * self.sc_u16_per_tile_group()
            }
            Self::Nvfp4G16 => 0,
        }
    }

    /// Validates `(n, k)` against the format's tiling and group-size constraints.
    pub fn validate_shape(self, n: usize, k: usize) -> Result<(), CpuMoeError> {
        match self {
            Self::W4A16G128 => xedeek_core::quant::w4a16::validate_w4a16_shape(n, k)?,
            Self::W4A16G32Asym => {
                xedeek_core::quant::w4a16_g32_asym::validate_w4a16_g32_asym_shape(n, k)?;
            }
            Self::W3A16G64 => xedeek_core::quant::w3a16::validate_w3a16_shape(n, k)?,
            Self::Q8G128 => validate_q8_g128_shape(n, k)?,
            Self::Nvfp4G16 => validate_nvfp4_shape(n, k)?,
        }
        Ok(())
    }

    /// Required `u32` element count for `[n, k]` quantized weights.
    #[must_use]
    pub const fn qweight_u32_count(self, n: usize, k: usize) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::qweight_u32_count(n, k),
            Self::W4A16G32Asym => W4A16G32AsymSpec::qweight_u32_count(n, k),
            Self::W3A16G64 => W3A16G64Spec::qweights_u32_count(n, k),
            Self::Q8G128 => Q8G128Spec::qweight_u32_count(n, k),
            Self::Nvfp4G16 => Nvfp4G16Spec::qweight_u32_count(n, k),
        }
    }

    /// Required `u16` FP16 scale count for `[n, k]` weights (`0` for `Nvfp4G16` `u8` scales).
    #[must_use]
    pub const fn scale_f16_count(self, n: usize, k: usize) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::scale_f16_count(n, k),
            Self::W4A16G32Asym => W4A16G32AsymSpec::scale_min_f16_count(n, k),
            Self::W3A16G64 => W3A16G64Spec::scales_f16_count(n, k),
            Self::Q8G128 => Q8G128Spec::scale_f16_count(n, k),
            Self::Nvfp4G16 => 0,
        }
    }

    /// Required scale payload size in bytes for `[n, k]` weights across all formats.
    #[must_use]
    pub const fn scale_byte_count(self, n: usize, k: usize) -> usize {
        match self {
            Self::Nvfp4G16 => Nvfp4G16Spec::scale_u8_count(n, k),
            Self::W4A16G128 | Self::W4A16G32Asym | Self::W3A16G64 | Self::Q8G128 => {
                self.scale_f16_count(n, k) * core::mem::size_of::<u16>()
            }
        }
    }
}

/// Active SIMD ISA backend used by `CpuMoeEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuMoeIsa {
    /// Portable scalar fallback.
    Scalar,
    /// x86-64 AVX2 (`avx2 + f16c + fma`).
    Avx2,
    /// x86-64 AVX-512 (`avx512f + avx512bw + avx512vl + f16c + fma`).
    Avx512,
    /// x86-64 AVX-512 BF16 (`avx512bf16 + avx512f + avx512bw + avx512vl + f16c + fma`).
    Avx512Bf16,
}

impl CpuMoeIsa {
    /// Human-readable ISA label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "Scalar",
            Self::Avx2 => "AVX2",
            Self::Avx512 => "AVX-512",
            Self::Avx512Bf16 => "AVX-512 BF16",
        }
    }

    /// Clamps `self` to the highest ISA supported by the current host CPU.
    ///
    /// Guarantees that dispatching to `Avx512Bf16`, `Avx512`, or `Avx2` target-feature
    /// kernels cannot execute unsupported instructions on older CPUs.
    #[must_use]
    pub fn clamp_to_supported(self) -> Self {
        match self {
            Self::Avx512Bf16 if cpu_supports_avx512_bf16_moe() => Self::Avx512Bf16,
            Self::Avx512Bf16 | Self::Avx512 if cpu_supports_avx512_moe() => Self::Avx512,
            Self::Avx512Bf16 | Self::Avx512 | Self::Avx2 if cpu_supports_avx2_moe() => Self::Avx2,
            _ => Self::Scalar,
        }
    }

    /// Converts this concrete ISA into a [`CpuIsaChoice`].
    #[must_use]
    pub const fn to_isa_choice(self) -> CpuIsaChoice {
        match self {
            Self::Scalar => CpuIsaChoice::Scalar,
            Self::Avx2 => CpuIsaChoice::Avx2,
            Self::Avx512 | Self::Avx512Bf16 => CpuIsaChoice::Avx512,
        }
    }
}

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

static POLICY_W4A16_ISA: AtomicU8 = AtomicU8::new(ISA_CHOICE_AUTO);
static POLICY_W3A16_ISA: AtomicU8 = AtomicU8::new(ISA_CHOICE_AUTO);

const fn encode_isa_choice(choice: CpuIsaChoice) -> u8 {
    match choice {
        CpuIsaChoice::Auto => ISA_CHOICE_AUTO,
        CpuIsaChoice::Avx512 => ISA_CHOICE_AVX512,
        CpuIsaChoice::Avx2 => ISA_CHOICE_AVX2,
        CpuIsaChoice::Scalar => ISA_CHOICE_SCALAR,
    }
}

const fn decode_isa_choice(raw: u8) -> CpuIsaChoice {
    match raw {
        ISA_CHOICE_AVX512 => CpuIsaChoice::Avx512,
        ISA_CHOICE_AVX2 => CpuIsaChoice::Avx2,
        ISA_CHOICE_SCALAR => CpuIsaChoice::Scalar,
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

/// Resolves a requested [`CpuIsaChoice`] against explicit host capability flags.
///
/// Always falls back safely (`Avx512 -> Avx2 -> Scalar`) if the requested ISA is not
/// supported on the target CPU.
#[must_use]
pub const fn resolve_isa_choice(
    choice: CpuIsaChoice,
    supports_avx512: bool,
    supports_avx2: bool,
) -> CpuMoeIsa {
    resolve_isa_choice_with_bf16(choice, false, supports_avx512, supports_avx2)
}

/// Resolves a requested [`CpuIsaChoice`] against explicit host capability flags including `AVX512-BF16`.
///
/// Always falls back safely (`Avx512Bf16 -> Avx512 -> Avx2 -> Scalar`) if the requested ISA is not
/// supported on the target CPU.
#[must_use]
pub const fn resolve_isa_choice_with_bf16(
    choice: CpuIsaChoice,
    supports_avx512_bf16: bool,
    supports_avx512: bool,
    supports_avx2: bool,
) -> CpuMoeIsa {
    match choice {
        CpuIsaChoice::Auto | CpuIsaChoice::Avx512 => {
            if supports_avx512_bf16 {
                CpuMoeIsa::Avx512Bf16
            } else if supports_avx512 {
                CpuMoeIsa::Avx512
            } else if supports_avx2 {
                CpuMoeIsa::Avx2
            } else {
                CpuMoeIsa::Scalar
            }
        }
        CpuIsaChoice::Avx2 => {
            if supports_avx2 {
                CpuMoeIsa::Avx2
            } else {
                CpuMoeIsa::Scalar
            }
        }
        CpuIsaChoice::Scalar => CpuMoeIsa::Scalar,
    }
}

/// Returns `true` if the host CPU supports AVX2 + F16C + FMA (`x86-64-v3`).
#[must_use]
pub fn cpu_supports_avx2_moe() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the host CPU supports all required AVX-512 instructions.
#[must_use]
pub fn cpu_supports_avx512_moe() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the host CPU supports AVX-512 BF16 (`avx512bf16`) plus all base AVX-512 MoE instructions.
#[must_use]
pub fn cpu_supports_avx512_bf16_moe() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_supports_avx512_moe() && std::is_x86_feature_detected!("avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the host CPU supports AVX-512 VBMI (`avx512vbmi`, `vpermt2b`) plus base AVX-512 MoE instructions.
#[must_use]
pub fn cpu_supports_avx512_vbmi_moe() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        cpu_supports_avx512_moe() && std::is_x86_feature_detected!("avx512vbmi")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the host CPU supports both `AVX-512 BF16` and `AVX-512 VBMI` (`vpermt2b` + `vdpbf16ps`).
#[must_use]
pub fn cpu_supports_avx512_bf16_vbmi_moe() -> bool {
    cpu_supports_avx512_bf16_moe() && cpu_supports_avx512_vbmi_moe()
}

/// Resolves active CPU MoE ISA (`AVX-512 BF16 -> AVX-512 -> AVX2 -> Scalar`), respecting
/// `XEDEEK_CPU_ISA=scalar|avx2|avx512|avx512bf16`.
#[must_use]
pub fn resolve_cpu_moe_isa() -> CpuMoeIsa {
    if let Some(env_isa) = parse_env_isa_override() {
        return env_isa;
    }
    resolve_isa_choice_with_bf16(
        CpuIsaChoice::Auto,
        cpu_supports_avx512_bf16_moe(),
        cpu_supports_avx512_moe(),
        cpu_supports_avx2_moe(),
    )
}

/// Resolves the active CPU MoE ISA for a specific weight format (`W4A16_G128` vs `W3A16_G64`).
///
/// Precedence:
/// 1. Explicit `XEDEEK_CPU_ISA=scalar|avx2|avx512|avx512bf16` environment override (clamped to host support).
/// 2. Process-wide policy set via [`set_cpu_moe_isa_policy`] (clamped to host support).
/// 3. Highest ISA supported by the host (`AVX-512 BF16 -> AVX-512 -> AVX2 -> Scalar`).
#[must_use]
pub fn resolve_cpu_moe_isa_for(fmt: MoeWeightFormat) -> CpuMoeIsa {
    if let Some(env_isa) = parse_env_isa_override() {
        return env_isa;
    }
    let policy = cpu_moe_isa_policy();
    let choice = match fmt {
        MoeWeightFormat::W4A16G128 | MoeWeightFormat::W4A16G32Asym => policy.w4a16,
        MoeWeightFormat::W3A16G64 => policy.w3a16,
        MoeWeightFormat::Q8G128 | MoeWeightFormat::Nvfp4G16 => CpuIsaChoice::Auto,
    };
    resolve_isa_choice_with_bf16(
        choice,
        cpu_supports_avx512_bf16_moe(),
        cpu_supports_avx512_moe(),
        cpu_supports_avx2_moe(),
    )
}

fn parse_env_isa_override() -> Option<CpuMoeIsa> {
    let env_val = std::env::var("XEDEEK_CPU_ISA").ok()?;
    let trimmed = env_val.trim();
    let requested = if trimmed.eq_ignore_ascii_case("scalar") {
        CpuMoeIsa::Scalar
    } else if trimmed.eq_ignore_ascii_case("avx2") {
        CpuMoeIsa::Avx2
    } else if trimmed.eq_ignore_ascii_case("avx512") {
        CpuMoeIsa::Avx512
    } else if trimmed.eq_ignore_ascii_case("avx512bf16")
        || trimmed.eq_ignore_ascii_case("avx512_bf16")
        || trimmed.eq_ignore_ascii_case("avx512-bf16")
    {
        CpuMoeIsa::Avx512Bf16
    } else {
        return None;
    };
    Some(requested.clamp_to_supported())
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
        let checks = [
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
        ];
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
    /// Validates that all four slices match canonical `Mxfp4G32Spec` lengths for `(latent, inter)`.
    pub fn validate(&self, latent: usize, inter: usize) -> Result<(), CpuMoeError> {
        use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
        let checks = [
            (
                "w1_qw",
                Mxfp4G32Spec::qweight_u32_count(inter, latent),
                self.w1_qw.len(),
            ),
            (
                "w1_sc",
                Mxfp4G32Spec::scale_u8_count(inter, latent),
                self.w1_sc.len(),
            ),
            (
                "w2_qw",
                Mxfp4G32Spec::qweight_u32_count(latent, inter),
                self.w2_qw.len(),
            ),
            (
                "w2_sc",
                Mxfp4G32Spec::scale_u8_count(latent, inter),
                self.w2_sc.len(),
            ),
        ];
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
        let checks = [
            (
                "gate_up_qw",
                Nvfp4G16Spec::qweight_u32_count(two_inter, hidden),
                self.gate_up_qw.len(),
            ),
            (
                "gate_up_sc",
                Nvfp4G16Spec::scale_u8_count(two_inter, hidden),
                self.gate_up_sc.len(),
            ),
            (
                "down_qw",
                Nvfp4G16Spec::qweight_u32_count(hidden, inter),
                self.down_qw.len(),
            ),
            (
                "down_sc",
                Nvfp4G16Spec::scale_u8_count(hidden, inter),
                self.down_sc.len(),
            ),
        ];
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
