//! Logical compilation unit identifiers, pack filename formatting, and compile-time kernel ABI hash.

#![forbid(unsafe_code)]

/// Default pack filename probed inside a kernels directory (re-exported from `xedeek-core`).
pub use xedeek_sys::KERNEL_PACK_FILENAME as DEFAULT_PACK_FILENAME;

/// Standalone `.zebin_pack` filename for Intel Arc Battlemage (`bmg-g21`, e.g. B580 / B570).
pub const BMG_G21_PACK_FILENAME: &str = "xedeek_bmg_g21.zebin_pack";

/// Standalone `.zebin_pack` filename for architecture-independent SPIR-V IL fallback (`spir64`).
pub const SPIRV_PACK_FILENAME: &str = "xedeek_spir64.zebin_pack";

include!(concat!(env!("OUT_DIR"), "/kernel_abi_sha256.rs"));

/// Formats the canonical `.zebin_pack` filename for an `ocloc` architecture tag
/// (e.g. `"acm-g10"` -> `"xedeek_acm_g10.zebin_pack"`, `"bmg-g21"` -> `"xedeek_bmg_g21.zebin_pack"`).
#[must_use]
pub(crate) fn pack_filename_for_arch(arch: &str) -> String {
    format!("xedeek_{}.zebin_pack", arch.replace('-', "_"))
}

macro_rules! define_kernel_units {
    ($( $(#[$doc:meta])* $variant:ident = $id:literal => $file:literal ),* $(,)?) => {
        /// Compilation unit identifier for the compiled `.o` `.zebin` and `.so` SPIR-V bundles.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum KernelUnit {
            $( $(#[$doc])* $variant, )*
        }

        impl KernelUnit {
            /// All supported kernel units.
            pub const ALL: [KernelUnit; [ $( $id ),* ].len()] = [ $( Self::$variant, )* ];

            /// Compiled AOT object filename (`<tu>.cpp.o`) for `.zebin` extraction.
            #[inline]
            pub const fn file_name(self) -> &'static str {
                match self { $( Self::$variant => $file, )* }
            }

            /// Compiled SPIR-V shared object filename (`<tu>.cpp.so`) for `spir64` extraction.
            #[inline]
            pub(crate) fn spirv_file_name(self) -> String {
                let obj = self.file_name();
                format!("{}.so", obj.strip_suffix(".o").unwrap_or(obj))
            }

            /// Stable numeric ID encoded in `.zebin_pack` (`XZBP`) unit headers.
            #[inline]
            pub const fn id(self) -> u32 {
                match self { $( Self::$variant => $id, )* }
            }

            /// Decode a [`KernelUnit`] from its `.zebin_pack` numeric ID.
            #[inline]
            pub(crate) const fn from_id(id: u32) -> Option<Self> {
                match id {
                    $( $id => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

define_kernel_units! {
    /// Hyper-Connections (HC/DHC), MoE router, QSA indexer, and PLE kernels.
    HcQsaPle = 0 => "esimd_hc_qsa_ple.cpp.o",
    /// Gated DeltaNet conv1d, recurrent, chunked prefill, and replay kernels.
    GatedDeltanet = 1 => "esimd_gated_deltanet.cpp.o",
    /// Head-dim=256 GQA attention, QK-norm/Partial-RoPE, and paged KV scatter/gather kernels.
    GqaRope = 2 => "esimd_gqa_rope.cpp.o",
    /// W4A16 GEMV/DPAS linear and fused gate-up SiLU kernels.
    W4a16Gemv = 3 => "esimd_w4a16_gemv.cpp.o",
    /// W3A16 MoE expert gate-up and down-projection kernels.
    MoeW3a16 = 4 => "esimd_moe_w3a16.cpp.o",
    /// W4A16 MoE expert gate-up, down-projection, and hot-pack kernels.
    MoeW4a16 = 5 => "esimd_moe_w4a16.cpp.o",
    /// RMSNorm, residual add, and Eagle3 norm-concat kernels.
    NormsRope = 6 => "esimd_norms_rope.cpp.o",
    /// Embedding lookup, FP16/FP32 conversion, argmax, and Q8 LM-head kernels.
    EmbedSample = 7 => "sycl_embed_sample.cpp.o",
    /// DFlash2 speculative draft model kernels.
    Dflash2 = 8 => "esimd_dflash2.cpp.o",
    /// Flash decoding / XMX prefill attention kernels.
    FlashAttn = 9 => "esimd_flash_attn.cpp.o",
    /// Sliding-window and relative-bias attention decode/verify kernels.
    SwaAttn = 10 => "esimd_swa_attn.cpp.o",
    /// Looped-depth transformer auxiliary ops and MTP drafter kernels.
    LoopOps = 11 => "esimd_loop_ops.cpp.o",
    /// Native lossless NVFP4_G16 dense linear and MoE expert kernels.
    Nvfp4 = 12 => "esimd_nvfp4.cpp.o",
    /// Native lossless MXFP4_G32 MoE expert and GptOss router kernels.
    Mxfp4 = 13 => "esimd_mxfp4.cpp.o",
    /// Head-dim=64 GQA attention with SWA ring buffer, learned sinks, and FP16 bias/pad epilogues.
    Gqa64Sink = 14 => "esimd_gqa64_sink.cpp.o",
    /// Multi-Head Latent Attention (MLA) compressed KV, absorbed decode, XMX prefill, and `noaux_tc` router.
    Mla = 15 => "esimd_mla.cpp.o",
    /// Mistral 5 (`NemoChonk`) Wide Residual, GDP Householder=3 recurrence, DSA indexer/MQA-1, and router.
    NemoChonk = 16 => "esimd_nemochonk.cpp.o",
    /// Native `W4A16_G32_ASYM` (`5.00 bpw`) dense linear and fused gate+up SwiGLU kernels.
    W4a16G32Asym = 17 => "esimd_w4a16_g32_asym.cpp.o",
    /// Native `W4A16_G32_ASYM` (`5.00 bpw`) MoE expert gate+up and down-projection kernels.
    MoeW4a16G32Asym = 18 => "esimd_moe_w4a16_g32_asym.cpp.o",
    /// Native lossless `MXFP8_G32`, `Q6_K`, and `Q5_K` dense linear, `lm_head`, and Gate+Up+SwiGLU kernels.
    DenseQuant = 19 => "esimd_dense_quant.cpp.o",
    /// Native zero-float low-bit (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`) dense linear & `lm_head` kernels.
    LowBitDense = 20 => "esimd_lowbit_dense.cpp.o",
    /// Native zero-float low-bit (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`, `Q2_K`/`Q2_0`, `IQ2_XXS/XS/S`) MoE kernels.
    MoeLowBit = 21 => "esimd_moe_lowbit.cpp.o",
    /// Mamba-2 selective state-space (SSD) strided conv1d+SiLU, recurrent/prefill scan, and gated group RMSNorm kernels.
    Mamba2 = 22 => "esimd_mamba2.cpp.o",
}

impl KernelUnit {
    /// The 9 required `.o` kernel units.
    pub(crate) const REQUIRED: [KernelUnit; 9] = [
        Self::HcQsaPle,
        Self::GatedDeltanet,
        Self::GqaRope,
        Self::W4a16Gemv,
        Self::MoeW3a16,
        Self::MoeW4a16,
        Self::NormsRope,
        Self::EmbedSample,
        Self::Nvfp4,
    ];
}
