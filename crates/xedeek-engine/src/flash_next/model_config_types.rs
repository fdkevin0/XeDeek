//! Configuration and device-slice primitives for [`crate::flash_next::model_types::LoadedModel`].

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use xedeek_core::model_registry::WeightPrecision;
pub use xedeek_hf::PleRamQuant;
use xedeek_l0::{ComputeSink, KernelCatalog, L0Result};

pub use crate::causal_target::DevSlice;
pub use crate::linear_dispatch::{LinearWeight, WeightQuant};

/// Optional explicit override for cold-expert host backing (e.g. parsed from `XEDEEK_COLD_EXPERT_MMAP`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ColdExpertBackingOverride {
    /// Choose automatically from probed host RAM and spill filesystem headroom.
    #[default]
    Auto,
    /// Force resident heap vectors.
    ForceHeap,
    /// Force unlinked `O_TMPFILE` mmap when sufficient disk headroom is available.
    ForceTmpFileMmap,
}

/// Prefill execution parity mode for `FlashNextMoe` prompts and prefix checkpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillParityMode {
    /// Wide chunked prefill (`PrefillPlan::Chunked`) with no `0..63` decode-tile tail fallback
    /// or extra unaligned-prompt NVMe boundary snapshot.
    #[default]
    Fast,
    /// Bitwise prefill-vs-decode parity (`PrefillPlan::PageTail`) on Qwen4 indirect-expert
    /// `B == 1`, `prefill_chunk_m == 512` loads: uses `M <= 4` decode tiles on the open 64-token
    /// KV page and writes an aligned chunk boundary snapshot for NVMe prefix reuse.
    StrictBitwise,
}

impl ColdExpertBackingOverride {
    /// Parses `"0"`/`"false"`/`"heap"` vs `"1"`/`"true"`/`"mmap"`/`"tmpfile"` into an override.
    #[must_use]
    pub fn parse_env(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "false" | "heap") => Self::ForceHeap,
            Some("1" | "true" | "mmap" | "tmpfile") => Self::ForceTmpFileMmap,
            _ => Self::Auto,
        }
    }
}

/// Maximum concurrent continuous-batching slots supported by `FlashNextRunner` (`1..=8`).
pub const MAX_FLASH_NEXT_BATCH_SIZE: usize = 8;
pub use crate::moe::PREFILL_CHUNK_M;
/// Maximum PCIe cold-miss staging slots per prefill wave (`16`).
pub const MAX_PCIE_MISSES: usize = 16;

/// Dynamic Hyper-Connections (`dhc4_fused_2k`: split into `dhc_down` vs `dhc_up` by kernel name).
pub const OP_TAG_DHC: u8 = 1;
/// Hyper-Connections residual block injection (`hc_block_inject`, `hc_dual_block_inject_with_residual`).
pub const OP_TAG_HC_INJECT: u8 = 2;
/// GDN QKV + Z input projection.
pub const OP_TAG_GDN_QKV_Z: u8 = 3;
/// GDN A/B projection + causal Conv1D + SiLU.
pub const OP_TAG_GDN_AB_CONV: u8 = 4;
/// GDN linear recurrent state update step.
pub const OP_TAG_GDN_RECURRENT: u8 = 5;
/// GDN output projection.
pub const OP_TAG_GDN_OUT: u8 = 6;
/// QSA full-attention layers (QKV/gate/idx proj + QKNorm/RoPE/KV-write + indexer + GQA decode + O-proj).
pub const OP_TAG_QSA_ALL: u8 = 7;
/// MoE router top-k + device hot-pack builder.
pub const OP_TAG_MOE_ROUTER_PACK: u8 = 8;
/// MoE routed experts gate+up+SwiGLU (W3A16 or W4A16).
pub const OP_TAG_MOE_W3_GU: u8 = 9;
/// MoE routed experts down projection + weighted accumulate (W4A16 or W3A16).
pub const OP_TAG_MOE_W4_DN: u8 = 10;
/// Shared expert gate+up+SiLU and down projection.
pub const OP_TAG_SHARED_EXPERT: u8 = 11;
/// Layer-1 PLE N-gram projection + gate/conv/add + embedding staging.
pub const OP_TAG_PLE_EMBED: u8 = 12;
/// Final LM head projection + GPU argmax.
pub const OP_TAG_LM_HEAD_ARGMAX: u8 = 13;

/// Options controlling model loading and heterogeneous execution.
#[derive(Debug, Clone)]
pub struct FlashNextLoadOptions {
    /// Keep packed checkpoint matrices and execute floating projections as FP16 by default.
    pub weight_precision: WeightPrecision,
    /// Directory holding compiled `*.cpp.o` `.zebin` bundles.
    pub kernels_dir: PathBuf,
    /// Layer-1 PLE N-gram table backing mode (`Bf16Direct` zero-copy HF mmap by default, or `Q8_0`/`W4a16` in RAM).
    pub ple_quant: PleRamQuant,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Optional explicit hot experts per layer (`None` = auto-fit VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// Optional explicit VRAM cap in bytes (`None` = auto probe / default 14.83 GiB cap).
    pub vram_cap_bytes: Option<u64>,
    /// Enable non-uniform water-filled hot slot capacities across the 48 layers.
    pub nonuniform_slots: bool,
    /// Enable async TinyLFU hot/cold promotions during decode.
    pub enable_eplb: bool,
    /// CPU worker thread count for AVX-512 cold MoE (`0` = auto detect).
    pub cpu_threads: usize,
    /// Maximum prompt tokens processed per prefill chunk (`<= 512`).
    pub prefill_chunk_m: usize,
    /// Prefill execution parity mode (`Fast` wide chunked prefill by default, or `StrictBitwise`
    /// for bitwise prefill-vs-decode parity on supported Qwen4 `B == 1`, `prefill_chunk_m == 512` runs).
    pub prefill_parity: PrefillParityMode,
    /// Reserved PCIe staging capacity in experts (default `MAX_PCIE_MISSES`).
    pub pcie_miss_cap: usize,
    /// Extra VRAM headroom subtracted from the effective budget cap (e.g. for embedded MTP drafter).
    pub vram_extra_reserve_bytes: u64,
    /// Optional L2 NVMe SSD persistent prefix cache directory (`None` disables L2 NVMe).
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
    /// Maximum concurrent continuous-batching slots (`1..=8`, default `1` = zero extra VRAM).
    pub max_batch_size: usize,
    /// Optional spill directory for unlinked `O_TMPFILE` cold-expert mmaps (`None` = OS temp dir).
    pub cold_expert_spill_dir: Option<PathBuf>,
    /// Optional explicit override for cold-expert host backing (`Auto` by default).
    pub cold_expert_backing: ColdExpertBackingOverride,
    /// Dynamic MoE router top-p cumulative weight pruning threshold (`1.0` = disabled).
    pub moe_top_p: f32,
    /// Minimum routed experts retained per token when `moe_top_p < 1.0` (`0` = default `2`).
    pub moe_min_k: usize,
    /// Optional `max_ctx` threshold above which QSA cold KV pages spill/stream via NVMe
    /// (`None` = `131_072` tokens so `<= 128K` stays on the zero-overhead contiguous Host-USM path).
    pub qsa_nvme_threshold_tokens: Option<usize>,
    /// Optional bounded Pinned Host-USM window size in 64-token pages when QSA NVMe streaming is
    /// active (`None` = `512` pages = `32,768` tokens).
    pub qsa_cold_window_pages: Option<usize>,
}

impl Default for FlashNextLoadOptions {
    fn default() -> Self {
        Self {
            weight_precision: WeightPrecision::Native,
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            ple_quant: PleRamQuant::Bf16Direct,
            max_ctx: 4096,
            hot_experts_per_layer: None,
            vram_cap_bytes: None,
            nonuniform_slots: true,
            enable_eplb: true,
            cpu_threads: 0,
            prefill_chunk_m: PREFILL_CHUNK_M,
            prefill_parity: PrefillParityMode::Fast,
            pcie_miss_cap: MAX_PCIE_MISSES,
            vram_extra_reserve_bytes: 0,
            kv_cache_dir: None,
            kv_cache_disk_gb: 32.0,
            kv_cache_ttl_hours: 72.0,
            max_batch_size: 1,
            cold_expert_spill_dir: None,
            cold_expert_backing: ColdExpertBackingOverride::Auto,
            moe_top_p: 1.0,
            moe_min_k: 0,
            qsa_nvme_threshold_tokens: None,
            qsa_cold_window_pages: None,
        }
    }
}

/// Device slices for one dynamic hyper-connection block.
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicHcDeviceWeights {
    pub(crate) active: bool,
    pub(crate) quant: WeightQuant,
    pub(crate) lowrank: i32,
    pub(crate) up_k_pad: i32,
    pub(crate) hc_norm: DevSlice,
    pub(crate) down: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) inject_w: DevSlice,
}

/// Dynamic operands for [`DynamicHcDeviceWeights::fused_2k`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DhcFusedLaunchArgs {
    pub(crate) x_hc: u64,
    pub(crate) hc_normed_scratch: u64,
    pub(crate) hc_mid_pad_scratch: u64,
    pub(crate) out_mixed: u64,
    pub(crate) out_post: Option<u64>,
    pub(crate) hidden: i32,
    pub(crate) eps: f32,
    pub(crate) m: i32,
}

impl DynamicHcDeviceWeights {
    /// Returns whether these DHC weights and `(hidden, m)` satisfy the fused 2-kernel pipeline.
    #[inline]
    pub(crate) const fn supports_fused_2k(&self, hidden: i32, m: i32) -> bool {
        matches!(self.quant, WeightQuant::W4A16G128 | WeightQuant::Q8G128)
            && m > 0
            && m <= 8
            && hidden > 0
            && hidden % 32 == 0
            && self.lowrank > 0
            && self.lowrank % 16 == 0
            && self.up_k_pad >= self.lowrank
            && self.up_k_pad % 128 == 0
    }

    /// Launches the fused 2-kernel Dynamic HC-4 pipeline for the weight quantization format.
    #[inline]
    pub(crate) fn fused_2k<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        args: DhcFusedLaunchArgs,
    ) -> L0Result<()> {
        let format = match self.quant {
            WeightQuant::W4A16G128 => xedeek_l0::DhcWeightFormat::W4A16,
            WeightQuant::Q8G128 => xedeek_l0::DhcWeightFormat::Q8_0,
            other @ (WeightQuant::F16 | WeightQuant::Nvfp4G16 | WeightQuant::W4A16G32Asym) => {
                return Err(xedeek_l0::L0Error::InvalidArgument(format!(
                    "DHC fused_2k supports only W4A16G128 or Q8G128 (got {other:?})"
                )));
            }
        };
        xedeek_l0::MiscKernels::new(catalog).dhc4_fused_2k(
            sink,
            &xedeek_l0::DhcFused2kArgs {
                format,
                x_hc: args.x_hc,
                hc_norm_w: self.hc_norm.addr(),
                inject_w_f16: self.inject_w.opt_addr(),
                down_w: self.down.w.addr(),
                down_s: self.down.s.addr(),
                up_w: self.up.w.addr(),
                up_s: self.up.s.addr(),
                hc_normed_scratch: args.hc_normed_scratch,
                hc_mid_pad_scratch: args.hc_mid_pad_scratch,
                out_mixed: args.out_mixed,
                out_post: args.out_post,
                hidden: args.hidden,
                lowrank: self.lowrank,
                up_k_pad: self.up_k_pad,
                eps: args.eps,
                m: args.m,
                prev_block_out: None,
                prev_h_post: None,
                x_hc_injected_out: None,
            },
            None,
            &[],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_parity_mode_defaults_to_fast_and_roundtrips_kebab_case() {
        assert_eq!(PrefillParityMode::default(), PrefillParityMode::Fast);
        assert_eq!(
            FlashNextLoadOptions::default().prefill_parity,
            PrefillParityMode::Fast
        );
        assert_eq!(
            serde_json::to_string(&PrefillParityMode::Fast).unwrap(),
            "\"fast\""
        );
        assert_eq!(
            serde_json::to_string(&PrefillParityMode::StrictBitwise).unwrap(),
            "\"strict-bitwise\""
        );
        assert_eq!(
            serde_json::from_str::<PrefillParityMode>("\"fast\"").unwrap(),
            PrefillParityMode::Fast
        );
        assert_eq!(
            serde_json::from_str::<PrefillParityMode>("\"strict-bitwise\"").unwrap(),
            PrefillParityMode::StrictBitwise
        );
        assert!(serde_json::from_str::<PrefillParityMode>("\"StrictBitwise\"").is_err());
    }
}
