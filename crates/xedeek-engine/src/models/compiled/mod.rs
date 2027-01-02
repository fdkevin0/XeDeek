//! Unified compiled static fused-opcode engine (`ModelPlan -> CompiledProgram -> CompiledEngine`)
//! covering dense GQA-128 (`Qwen3`/`Llama`/`Mistral`), hybrid GDN + PRoPE GQA-256 (`Qwen3.5`/`Qwen3.8`),
//! HybridMoE (`Qwen3-30B-A3B`), MLA MoE (`GLM-4.7-Flash`/`DeepSeek-V3`), GQA-64 (`gpt-oss`),
//! looped `AttnRes` (`Inkling`), and WideResidual GDP/DSA + Latent MXFP4 MoE (`NemoChonk`).

pub(crate) mod attnres;
mod budget;
mod dc_box;
pub(crate) mod exec;
pub(crate) mod loader;
pub(crate) mod mtp_verify;
pub(crate) mod ops;
pub(crate) mod prefix_host;
pub mod program;
mod spec;
mod target;
pub(crate) mod wide_prefix;
mod ws;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use xedeek_core::arch::{AttnWindow, LayerPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig};
use xedeek_gpu::{
    CommandListGraph, CommandQueue, DeviceArena, DeviceBuffer, KernelCatalog, L0Runtime,
    PagedKvBufs, PinnedHostBuffer, INKLING_SCONV_RING_SLOTS,
};
use xedeek_model_io::PleRamQuant;
use xedeek_runtime::api::{MultimodalEmbedding, MultimodalSpanKey};
use xedeek_runtime::telemetry::RequestResourceSnapshot;

use crate::causal_target::{
    AdaptiveKMode, AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice, ExpertQuant, MAX_VERIFY_M,
};
use crate::gdn::GdnLayerWeights;
use crate::kv::dc_box::{DcBoxConfig, L4WorkingSetConfig};
use crate::kv::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};
use crate::kv::paged::{KvPagePool, PagedKvDevice, PagedKvView};
use crate::kv::{PrefillPlan, KV_PAGE_TOKENS};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::lm_head::{GpuBitmaskStaging, LmHeadDevice};
use crate::model_loader::{DenseMlpWeights as FusedDenseMlpWeights, QkvWeight};
use crate::moe::{
    HotExpertSlices, LblHostWorkspace, MoeExecutor, MoePass, OwnedLayerExperts, MAX_PCIE_MISSES,
};
use crate::multimodal::{ActiveMultimodalState, MropeShape, MultimodalGeometry};
use crate::ple::table::PleTableState;
use crate::policy::host_memory::ColdExpertBackingOverride;
use crate::policy::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::prefix_cache::radix::{RadixInsertOpts, RadixPrefixTree};
use crate::prefix_cache::state_l1::{StateArenaFingerprint, StateArenaL1Cache};
use crate::prefix_cache::{
    PrefixCacheManager, PrefixCacheProbe, PrefixCacheStats, RewindKeepConfig,
};
use crate::spec_driver::MtpAdaptiveKController;
use crate::state::{SnapshotMask, StateArena};
use crate::telemetry::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::EngineError;

pub use crate::gdn::gdn_slot_state_bytes;
#[cfg(test)]
pub(crate) use dc_box::CompiledSparseOverride;
pub(crate) use dc_box::{plan_zero_host_kv_window, SparseOverrideSource};
pub use dc_box::{CompiledDcBoxState, MlaDcBoxSelection};
pub(crate) use ops::dhc::PackedMoeLayerWeights;
pub use ops::dhc::{DynamicHcDeviceWeights, HcLayerWeights, PrefillParityMode};
pub(crate) use ops::gdn::GdnVerifyMode;
pub(crate) use ops::mamba2::{mamba2_layer_state_bytes, Mamba2LayerWeights};
pub use ops::qsa::QsaLayerDeviceWeights;
pub(crate) use ops::qsa::TieredKvDevice;
pub(crate) use ops::{GdnSpecRollback, MutableDecodePatch};
pub use program::{
    expand_plan_visits, expand_plan_visits_with_pass, lower_model_plan, peephole_fuse,
    AttnResNormKind, CompiledMoeAct, CompiledProgram, CompiledRouterKind, FusedOp, FusionStats,
    LowerConfig, WideResRole, WsSlot,
};
pub(crate) use ws::*;

/// Maximum concurrent continuous-batching slots for standard GQA / MLA / AttnRes targets (`8`).
pub const MAX_COMPILED_BATCH_SIZE: usize = MAX_VERIFY_M;
/// Maximum concurrent continuous-batching slots when GDN recurrent layers are present (`4`).
pub const MAX_GDN_BATCH_SIZE: usize = 4;

pub(crate) const COMPILED_PREFILL_CHUNK_M: usize = 256;
pub(crate) const COMPILED_HEAD_DIM_GQA64: usize = 64;
pub(crate) const GPT_OSS_SWIGLU_ALPHA: f32 = 1.702;

#[inline]
pub(crate) const fn cfg_uses_bias_router(cfg: &ModelConfig) -> bool {
    cfg.moe.uses_bias_router
        || cfg.moe.swiglu_limit > 0.0
        || matches!(cfg.family, xedeek_core::ModelFamily::GptOssMoe)
}

#[inline]
pub(crate) const fn cfg_supports_mutable_m1_graph(cfg: &ModelConfig) -> bool {
    cfg.mixer.supports_mutable_m1_graph
        || cfg.mixer.attn_sinks
        || matches!(cfg.family, xedeek_core::ModelFamily::GptOssMoe)
}
/// Maximum tokens per WideResidual (`NemoChonk`) prefill chunk.
pub(crate) const NEMOCHONK_PREFILL_CHUNK_M: usize = 128;
pub(crate) const NEMOCHONK_MAX_TOPK: usize = 16;
pub(crate) const NEMOCHONK_MTP_MAX_K: usize = 3;
/// Maximum speculative verify draft count (`M = 1 + K <= MAX_VERIFY_M`) for WideResidual targets.
pub(crate) const WIDE_VERIFY_MAX_K: usize = MAX_VERIFY_M - 1;
/// Compressed MLA KV latent rank (`512`).
pub const MLA_KV_LORA_RANK: usize = 512;
/// Compressed MLA RoPE head dimension (`64`).
pub const MLA_ROPE_DIM: usize = 64;
/// Compressed MLA `Q8_0_G32` groups per token (`512 / 32 = 16`).
pub const MLA_KV_GROUPS: usize = MLA_KV_LORA_RANK / 32;
/// Total compressed MLA KV bytes per token per layer (`512 + 32 + 128 = 672 B`).
pub const MLA_KV_BYTES_PER_TOK_LAYER: usize = 672;
pub(crate) const MLA_MAX_SPLITS: usize = 64;
pub(crate) const INKLING_UNPADDED_VOCAB: usize = 200_058;
pub(crate) const INKLING_MAX_MOE_GROUPS: usize = 384;
pub(crate) const ATTNRES_IO_OUT_OFF: usize = COMPILED_PREFILL_CHUNK_M * 4;
pub(crate) const ATTNRES_IO_KEFF_OFF: usize = (COMPILED_PREFILL_CHUNK_M + 1) * 4;

/// Policy for Level Zero mutable [`CommandListGraph`] replay on `M == 1` pure-GPU decode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GraphReplayPolicy {
    /// Always submit directly to `ImmediateList`.
    Disabled,
    /// Select the empirically fastest safe transport (direct `ImmediateList` on Arc A770).
    #[default]
    Auto,
    /// Force live `MutableCmdListExp` record -> POD arg patch -> replay on eligible `M == 1` steps.
    Force,
}

impl GraphReplayPolicy {
    /// Returns `true` when `forward_chunk_slot` should actively use mutable graph replay.
    #[inline]
    #[must_use]
    pub const fn should_replay_live(self) -> bool {
        matches!(self, Self::Force)
    }
}

/// Level Zero [`CommandListGraph`] decode-step recording and replay manager for [`CompiledEngine`].
#[derive(Default)]
pub struct CompiledGraphReplay {
    policy: GraphReplayPolicy,
    pub(crate) graph: Option<CommandListGraph>,
    pub(crate) fallback_queue: Option<CommandQueue>,
    pub(crate) recorded_key: Option<(usize, usize)>,
    pub(crate) recorded_slot_lm: Option<(usize, CompiledLmMode)>,
    pub(crate) patches: Vec<MutableDecodePatch>,
}

impl CompiledGraphReplay {
    /// Creates an empty, unrecorded [`CompiledGraphReplay`] state (`0 B` overhead until used).
    #[must_use]
    pub const fn new() -> Self {
        Self::with_policy(GraphReplayPolicy::Auto)
    }
    /// Creates an empty [`CompiledGraphReplay`] state with explicit [`GraphReplayPolicy`].
    #[must_use]
    pub const fn with_policy(policy: GraphReplayPolicy) -> Self {
        args!(Self; policy: policy, graph: None, fallback_queue: None, recorded_key: None, recorded_slot_lm: None, patches: Vec::new())
    }
    /// Active [`GraphReplayPolicy`].
    #[must_use]
    pub const fn policy(&self) -> GraphReplayPolicy {
        self.policy
    }
    /// Updates [`GraphReplayPolicy`] and invalidates any cached graph if disabled.
    pub fn set_policy(&mut self, policy: GraphReplayPolicy) {
        self.policy = policy;
        if !policy.should_replay_live() {
            self.invalidate();
        }
    }
    /// Returns the currently recorded `(slot, pos)` key if a closed graph is cached.
    #[must_use]
    pub const fn recorded_key(&self) -> Option<(usize, usize)> {
        self.recorded_key
    }
    /// Number of kernel launches recorded inside the cached graph (`0` if unrecorded).
    #[must_use]
    pub fn launch_count(&self) -> usize {
        self.graph
            .as_ref()
            .map_or(0, CommandListGraph::launch_count)
    }
    /// Invalidates any cached recorded graph key and mutable patch descriptors.
    pub fn invalidate(&mut self) {
        (self.recorded_key, self.recorded_slot_lm) = (None, None);
        self.patches.clear();
    }
}

/// Level Zero graph replay transport actually executed by [`CompiledEngine::replay_decode_step_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayPath {
    /// Replayed via `zeCommandListImmediateAppendCommandListsExp` on the immediate list.
    ImmediateExp,
    /// Replayed via `zeCommandQueueExecuteCommandLists` fallback queue.
    CommandQueue,
}

/// Output readout mode for single-token forward (`M=1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitReadout {
    /// Skip LM head and synchronize state updates only.
    Skip,
    /// Compute LM head and return argmax token ID only.
    ArgmaxOnly,
    /// Compute LM head and return both argmax token ID and full FP32 logits.
    FullLogits,
}

impl LogitReadout {
    /// Derives [`LogitReadout`] from `(compute_logits, want_logits)`.
    #[must_use]
    pub const fn from_flags(compute_logits: bool, want_logits: bool) -> Self {
        match (compute_logits, want_logits) {
            (false, _) => Self::Skip,
            (true, true) => Self::FullLogits,
            (true, false) => Self::ArgmaxOnly,
        }
    }
}

/// Execution phase for single-token forward (`M=1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleTokenPhase {
    /// Autoregressive decode step.
    Decode,
    /// Single-token prompt prefill step.
    Prefill,
}

/// Typed options for [`CompiledEngine::forward_dhc_single_token_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleTokenDecodeOpts {
    /// LM-head readout mode.
    pub readout: LogitReadout,
    /// Decode vs single-token prefill phase.
    pub phase: SingleTokenPhase,
    /// Whether async EPLB hot/cold expert promotions are permitted.
    pub allow_eplb: bool,
}

impl SingleTokenDecodeOpts {
    /// Decode options with EPLB enabled and optional full FP32 logits.
    #[must_use]
    pub const fn decode(want_logits: bool) -> Self {
        args!(Self; readout: LogitReadout::from_flags(true, want_logits), phase: SingleTokenPhase::Decode, allow_eplb: true)
    }
    /// Greedy decode options (`argmax` only, EPLB enabled).
    #[must_use]
    pub const fn decode_greedy() -> Self {
        Self::decode(false)
    }
    /// Single-token prefill options (`allow_eplb = false`).
    #[must_use]
    pub const fn prefill(compute_logits: bool, want_logits: bool) -> Self {
        args!(Self; readout: LogitReadout::from_flags(compute_logits, want_logits), phase: SingleTokenPhase::Prefill, allow_eplb: false)
    }
}

/// Cumulative MoE routing and EPLB residency statistics.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompiledMoeStats {
    /// Total routed expert evaluations across all MoE layers and tokens.
    pub total_routed: u64,
    /// Routed expert evaluations served from VRAM hot slots.
    pub vram_hits: u64,
    /// Routed expert evaluations served by the CPU cold-expert path.
    pub cpu_misses: u64,
    /// Total async/sync EPLB expert promotions performed.
    pub eplb_promotions: u64,
    /// Total `(layer, token)` MoE steps executed.
    pub total_layer_tokens: u64,
}

impl CompiledMoeStats {
    /// Fraction of routed expert evaluations served from VRAM.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.total_routed > 0 {
            (self.vram_hits as f64) / (self.total_routed as f64)
        } else {
            1.0
        }
    }

    /// Mean active experts per token per layer.
    #[must_use]
    pub fn mean_active_experts(&self) -> f64 {
        if self.total_layer_tokens > 0 {
            (self.total_routed as f64) / (self.total_layer_tokens as f64)
        } else {
            0.0
        }
    }
}

/// Diagnostic probe snapshot captured from selected WideResidual blocks during golden parity.
#[derive(Debug, Clone)]
pub struct NemoChonkBlockProbe {
    /// Block index (`0..num_blocks`).
    pub block_idx: usize,
    /// Last-token top-K routed expert IDs (if MoE block).
    pub moe_top_ids: Vec<i32>,
    /// Last-token top-K routed expert weights (if MoE block).
    pub moe_top_wts: Vec<f32>,
    /// L2 norm of each of the 3 FP32 Wide Residual streams after this block.
    pub streams_l2: [f32; 3],
}

/// Output of [`CompiledEngine::forward_with_probes`].
#[derive(Debug, Clone)]
pub struct NemoChonkProbeOutput {
    /// Greedy argmax next token ID.
    pub next_token: i32,
    /// Optional FP32 logits for the last token.
    pub logits: Option<Vec<f32>>,
    /// All-token final post-norm hidden states (`[m, dim]` FP16 bytes).
    pub hidden_f16: Vec<u8>,
    /// Per-block diagnostic probes.
    pub probes: Vec<NemoChonkBlockProbe>,
}

/// Output of [`CompiledEngine::forward_mtp_step`].
#[derive(Debug, Clone)]
pub struct NemoChonkMtpOutput {
    /// Greedy argmax predicted next token ID.
    pub pred_token: i32,
    /// Post-MTP hidden states (`[m, dim]` FP16 bytes).
    pub hidden_f16: Vec<u8>,
    /// Optional FP32 logits for the last token.
    pub logits: Option<Vec<f32>>,
}

/// Loader and runtime options for [`CompiledEngine`] / [`crate::CompiledRunner`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "public load options mirror CLI/config flags"
)]
#[derive(Debug, Clone)]
pub struct CompiledLoadOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` (or `.cpp.o` kernel bundles).
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=512`).
    pub prefill_chunk_m: usize,
    /// Maximum concurrent continuous-batching slots (`1..=8`, clamped to `4` for GDN, `1` for WideResidual).
    pub max_batch_size: usize,
    /// KV cache quantization format (`Q8_0`, `Q4_0`, or `K8V4`).
    pub kv_quant: KvQuantMode,
    /// Optional L2 NVMe `DirectBlockIo` prefix cache directory.
    pub kv_cache_dir: Option<PathBuf>,
    /// L2 NVMe prefix cache disk quota in GiB.
    pub kv_cache_disk_gb: f64,
    /// L2 NVMe prefix cache TTL in hours.
    pub kv_cache_ttl_hours: f64,
    /// Optional directory for `XDHOT02` persistent expert hotness rankings.
    pub hot_order_cache_dir: Option<PathBuf>,
    /// Hot experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe / default A770 cap).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Extra VRAM reserve subtracted from MoE budget (e.g. `350 MiB` for DFlash2 drafter).
    pub vram_extra_reserve_bytes: u64,
    /// Enable async BCS TinyLFU hot/cold expert promotion during decode.
    pub enable_eplb: bool,
    /// CPU MoE thread count (`0` = auto).
    pub cpu_threads: usize,
    /// Optional `rewind_keep` in-place L1 prefix rewind thresholds.
    pub rewind_keep: RewindKeepConfig,
    /// Optional opt-in `DC-Box` sparse decoding configuration (`None` = exact).
    pub dc_box: Option<DcBoxConfig>,
    /// Zero-Host-USM direct-to-NVMe cold KV spilling mode (`requires kv_cache_dir`).
    pub zero_host_kv: bool,
    /// Dynamic MoE top-p threshold (`1.0` = fixed top-k, `< 1.0` = dynamic pruning).
    pub moe_top_p: f32,
    /// Minimum experts retained when `moe_top_p < 1.0`.
    pub moe_min_k: usize,
    /// Policy governing live Level Zero mutable command-list graph replay (`M == 1`).
    pub graph_replay_policy: GraphReplayPolicy,
    /// Whether to load an embedded MTP drafter layer (e.g. `mtp_layers.0`) if present.
    pub load_mtp: bool,
    /// Maximum embedded MTP draft burst length (`1..=3`).
    pub mtp_draft_k: usize,
    /// Dynamic draft-length policy for embedded MTP (`Calibrated` by default).
    pub mtp_adaptive_k: AdaptiveKMode,
    /// Enable zero-VRAM 4-gram `PromptLookupIndex` + MTP hybrid drafting (`true` by default).
    pub use_prompt_lookup: bool,
    /// Layer-1 PLE N-gram table backing mode (`Bf16Direct` zero-copy HF mmap by default).
    pub ple_quant: PleRamQuant,
    /// Enable non-uniform water-filled hot slot capacities across MoE layers.
    pub nonuniform_slots: bool,
    /// Prefill parity mode for `DynamicHc` models (`Fast` chunked vs `StrictBitwise` page-tail).
    pub prefill_parity: PrefillParityMode,
    /// Reserved PCIe staging capacity in experts (`MAX_PCIE_MISSES`).
    pub pcie_miss_cap: usize,
    /// Optional spill directory for unlinked `O_TMPFILE` cold-expert mmaps.
    pub cold_expert_spill_dir: Option<PathBuf>,
    /// Optional explicit override for cold-expert host backing (`Auto` by default).
    pub cold_expert_backing: ColdExpertBackingOverride,
    /// Optional `max_ctx` threshold above which QSA cold KV pages spill via NVMe.
    pub qsa_nvme_threshold_tokens: Option<usize>,
    /// Optional bounded Pinned Host-USM window size in 64-token pages for QSA NVMe streaming.
    pub qsa_cold_window_pages: Option<usize>,
    /// Optional `Qwen4-35B-A3B-MFlashKV` 3-layer lookahead overlay path.
    pub mflashkv_overlay_path: Option<PathBuf>,
    /// Optional `L4` staggered double-buffered working-set + NVMe APST keepalive config.
    pub l4_working_set: Option<L4WorkingSetConfig>,
}

impl Default for CompiledLoadOptions {
    fn default() -> Self {
        args!(Self; kernels_dir: xedeek_gpu::resolve_kernels_path(), max_ctx: 16_384, prefill_chunk_m: COMPILED_PREFILL_CHUNK_M,
            max_batch_size: 1, kv_quant: KvQuantMode::Q8_0, kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB, kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS, hot_order_cache_dir: None,
            hot_experts_per_layer: None, vram_cap_bytes: None, vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            vram_extra_reserve_bytes: 0, enable_eplb: true, cpu_threads: 0, rewind_keep: RewindKeepConfig::default(), dc_box: None,
            zero_host_kv: false, moe_top_p: 1.0, moe_min_k: 8, graph_replay_policy: GraphReplayPolicy::Auto,
            load_mtp: true, mtp_draft_k: NEMOCHONK_MTP_MAX_K, mtp_adaptive_k: AdaptiveKMode::Calibrated,
            use_prompt_lookup: true,
            ple_quant: PleRamQuant::Bf16Direct, nonuniform_slots: true, prefill_parity: PrefillParityMode::Fast,
            pcie_miss_cap: MAX_PCIE_MISSES, cold_expert_spill_dir: None,
            cold_expert_backing: ColdExpertBackingOverride::Auto, qsa_nvme_threshold_tokens: None,
            qsa_cold_window_pages: None, mflashkv_overlay_path: None, l4_working_set: None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompiledAttnWindow {
    Full,
    Sliding { window: i32, ring_cap: i32 },
}

pub(crate) fn compiled_layer_window(layer: &LayerPlan, swa_ring_cap: i32) -> CompiledAttnWindow {
    match layer.token_mixer {
        TokenMixerSpec::Gqa {
            window: AttnWindow::Sliding(w),
            ..
        } => CompiledAttnWindow::Sliding {
            window: w as i32,
            ring_cap: swa_ring_cap,
        },
        _ => CompiledAttnWindow::Full,
    }
}

macro_rules! pod {
    ($ty:ty; $($f:ident = $v:expr),* $(,)?) => {{
        let mut s = <$ty>::default();
        $(s.$f = $v;)*
        s
    }};
}
macro_rules! args {
    ($($ty:ident)::+; $($f:ident : $v:expr),* $(,)?) => { $($ty)::+ { $($f: $v),* } };
}
macro_rules! dispatch_ctx {
    ($s:expr, $addrs:expr, $batch:expr, $lm:expr, $pass:expr, $aux:expr, $replay:expr, $gdp_snap:expr, $probes:expr, $patches:expr) => {
        dispatch_ctx!($s, $addrs, $batch, $lm, $pass, $aux, $replay, $gdp_snap, $probes, $patches, $crate::models::compiled::DhcExecFlags::default())
    };
    ($s:expr, $addrs:expr, $batch:expr, $lm:expr, $pass:expr, $aux:expr, $replay:expr, $gdp_snap:expr, $probes:expr, $patches:expr, $dhc_exec:expr) => {
        args!(CompiledDispatchCtx; catalog: &$s.catalog, cfg: &$s.cfg, weight_arena: &mut $s.weight_arena,
            state_arena: &$s.state_arena, ws_arena: &mut $s.ws_arena, norm_weights: &$s.norm_weights,
            wide_conns: &$s.wide_conns, wide_readout_w: $s.wide_readout_w,
            dhc_hc: &$s.dhc_hc, dhc_final: $s.dhc_final, dhc_exec: $dhc_exec,
            gdn_rec_alt_addr: $s.gdn_rec_alt.as_ref().map_or(0, DeviceBuffer::device_addr),
            gdn_rec_swapped: $s.gdn_rec_swapped,
            layers: &$s.layers, kv: $s.kv_store.view($addrs.page_table),
            gdn_planes: $s.planes.gdn, mamba2_planes: $s.planes.mamba2, qsa_k_idx_planes: &$s.planes.qsa_k_idx,
            gdp_planes: &$s.planes.gdp, dsa_planes: &$s.planes.dsa,
            ws: &$s.ws, nvfp4_seq: $s.nvfp4_seq.as_ref(), addrs: $addrs,
            sparse_overrides: $s.cache.dc_box.as_ref().map_or(SparseOverrideSource::None, SparseOverrideSource::DcBox),
            pad_k: $s.pad_k, prefill_chunk_m: $s.prefill_chunk_m, batch: $batch, lm_mode: $lm,
            moe_pass: $pass, moe_top_p: $s.moe.top_p, moe_min_k: $s.moe.min_k, capture_aux: $aux,
            record_gdn_replay: $replay, record_gdp_snaps: $gdp_snap, probe_blocks: $probes,
            spec_rollback: $s.spec.gdn_rollback.as_mut(),
            attn_res: $s.attn_res.as_ref().map($crate::models::compiled::AttnResRuntime::exec_ctx), mutable_patches: $patches)
    };
}
pub(crate) use {args, dispatch_ctx, pod};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledQuadIds(pub(crate) [usize; 4]);

impl CompiledQuadIds {
    fn resolve_n<const N: usize>(
        self,
        arena: &StateArena,
        slot: usize,
    ) -> Result<[DevSlice; N], EngineError> {
        let mut out = [DevSlice::null(); N];
        for (dst, &idx) in out.iter_mut().zip(&self.0[..N]) {
            *dst = arena.slice(idx, slot).ok_or_else(|| {
                EngineError::Runtime(format!("missing StateArena idx={idx} slot={slot}"))
            })?;
        }
        Ok(out)
    }
    pub(crate) fn resolve(self, a: &StateArena, s: usize) -> Result<[DevSlice; 4], EngineError> {
        self.resolve_n(a, s)
    }
    pub(crate) fn resolve3(self, a: &StateArena, s: usize) -> Result<[DevSlice; 3], EngineError> {
        self.resolve_n(a, s)
    }
}

pub(crate) enum CompiledKvStore {
    Arena {
        kv_planes: Vec<CompiledQuadIds>,
        full_page_table_host: Vec<i32>,
        kv_quant: KvQuantMode,
    },
    Paged(Box<PagedKvDevice>),
    Tiered(Box<TieredKvDevice>),
}

impl CompiledKvStore {
    pub(crate) const fn empty_arena() -> Self {
        Self::Arena {
            kv_planes: Vec::new(),
            full_page_table_host: Vec::new(),
            kv_quant: KvQuantMode::Q8_0,
        }
    }

    pub(crate) fn view(&self, static_pt_addr: u64) -> CompiledKvView<'_> {
        match self {
            Self::Arena {
                kv_planes,
                kv_quant,
                ..
            } => {
                args!(CompiledKvView::Arena; kv_planes: kv_planes, page_table: static_pt_addr, kv_quant: *kv_quant)
            }
            Self::Paged(kv) => CompiledKvView::Paged(kv.view()),
            Self::Tiered(tkv) => CompiledKvView::Tiered(tkv.as_ref()),
        }
    }

    pub(crate) fn page_table_slot(&self, slot: usize) -> &[i32] {
        match self {
            Self::Arena {
                full_page_table_host,
                ..
            } => full_page_table_host,
            Self::Paged(kv) => kv.page_table_slot(slot),
            Self::Tiered(tkv) => tkv.page_table_slot(slot),
        }
    }

    pub(crate) fn page_pool(&self) -> Option<&dyn KvPagePool> {
        match self {
            Self::Arena { .. } => None,
            Self::Paged(kv) => Some(kv.as_ref()),
            Self::Tiered(tkv) => tkv.kv_pool.as_ref().map(|p| &p.pool as &dyn KvPagePool),
        }
    }

    pub(crate) fn page_pool_mut(&mut self) -> Option<&mut dyn KvPagePool> {
        match self {
            Self::Arena { .. } => None,
            Self::Paged(kv) => Some(kv.as_mut()),
            Self::Tiered(tkv) => tkv
                .kv_pool
                .as_mut()
                .map(|p| &mut p.pool as &mut dyn KvPagePool),
        }
    }

    pub(crate) fn vram_cap_tokens(&self, max_ctx: usize) -> usize {
        match self {
            Self::Tiered(tkv) => tkv.qsa_vram_cap_tokens,
            Self::Arena { .. } | Self::Paged(_) => max_ctx,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CompiledKvView<'a> {
    Arena {
        kv_planes: &'a [CompiledQuadIds],
        page_table: u64,
        kv_quant: KvQuantMode,
    },
    Paged(PagedKvView<'a>),
    Tiered(&'a TieredKvDevice),
}

impl CompiledKvView<'_> {
    pub(crate) const fn kv_quant(&self) -> KvQuantMode {
        match self {
            Self::Arena { kv_quant, .. } => *kv_quant,
            Self::Paged(kv) => kv.kv_quant(),
            Self::Tiered(tkv) => tkv.kv_quant,
        }
    }

    pub(crate) fn resolve(
        &self,
        sa: &StateArena,
        kv_idx: usize,
        slot: usize,
    ) -> Result<PagedKvBufs, EngineError> {
        match *self {
            Self::Arena {
                kv_planes,
                page_table,
                ..
            } => {
                let s = kv_planes
                    .get(kv_idx)
                    .ok_or_else(|| EngineError::Runtime(format!("kv_idx {kv_idx} OOB")))?
                    .resolve(sa, slot)?;
                Ok(
                    args!(PagedKvBufs; k_pages: s[0].addr(), k_scales: s[1].addr(), v_pages: s[2].addr(), v_scales: s[3].addr(), page_table: page_table),
                )
            }
            Self::Paged(kv) => {
                let l = kv.layer(kv_idx)?;
                Ok(
                    args!(PagedKvBufs; k_pages: l.k_pages_addr(), k_scales: l.k_scales_addr(), v_pages: l.v_pages_addr(), v_scales: l.v_scales_addr(), page_table: kv.page_table_addr_slot(slot)?),
                )
            }
            Self::Tiered(tkv) => Ok(tkv.paged_bufs(kv_idx, slot)),
        }
    }

    pub(crate) fn resolve_mla3(
        &self,
        sa: &StateArena,
        visit: usize,
        slot: usize,
    ) -> Result<[DevSlice; 3], EngineError> {
        let Self::Arena { kv_planes, .. } = *self else {
            return Err(EngineError::Runtime("MLA requires Arena KV".into()));
        };
        kv_planes
            .get(visit)
            .ok_or_else(|| EngineError::Runtime(format!("MLA visit {visit} OOB")))?
            .resolve3(sa, slot)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledStaticAddrs {
    pub(crate) rope_addrs_per_slot: [(u64, u64); MAX_VERIFY_M],
    pub(crate) page_table: u64,
    pub(crate) slot_table: u64,
}

impl CompiledStaticAddrs {
    #[cfg(test)]
    pub(crate) const fn uniform(rc: u64, rs: u64, pt: u64, st: u64) -> Self {
        args!(Self; rope_addrs_per_slot: [(rc, rs); MAX_VERIFY_M], page_table: pt, slot_table: st)
    }

    pub(crate) fn rope_addrs_for_slot(&self, slot: usize) -> (u64, u64) {
        self.rope_addrs_per_slot
            .get(slot)
            .copied()
            .unwrap_or(self.rope_addrs_per_slot[0])
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ExecBatch<'a> {
    Single {
        slot: usize,
        m: usize,
        pos_start: usize,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

impl ExecBatch<'_> {
    pub(crate) const fn m(self) -> usize {
        match self {
            Self::Single { m, .. } => m,
            Self::Multi { slots, .. } => slots.len(),
        }
    }
    pub(crate) const fn iters_per_m(self) -> (usize, i32) {
        match self {
            Self::Single { m, .. } => (1, m as i32),
            Self::Multi { slots, .. } => (slots.len(), 1),
        }
    }
    pub(crate) const fn slot_pos_at(self, i: usize) -> (usize, usize) {
        match self {
            Self::Single {
                slot, pos_start, ..
            } => (slot, pos_start + i),
            Self::Multi { slots, positions } => (slots[i], positions[i]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompiledLmMode {
    Skip,
    LastOnly { write_logits_f32: bool },
    AllRows,
}

#[derive(Clone, Copy)]
pub(crate) struct AttnResExecCtx<'a> {
    pub(crate) globals: AttnResGlobals,
    pub(crate) layers: &'a [AttnResLayerWeights],
    pub(crate) ring_planes: &'a [CompiledQuadIds],
    pub(crate) visit_kv_slots: &'a [usize],
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
}

/// Device slices for DHC-4 final collapse and LM head.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DhcFinalWeights {
    pub(crate) final_norm: DevSlice,
    pub(crate) mean_hc_weights: DevSlice,
    pub(crate) final_dhc: DynamicHcDeviceWeights,
    pub(crate) lm_head: LinearWeight,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "internal DHC dispatch toggles"
)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DhcExecFlags {
    pub(crate) allow_fuse_hc: bool,
    pub(crate) use_fused_ab_conv: bool,
    pub(crate) use_chunked_gdn: bool,
    pub(crate) use_planar_qkv: bool,
    pub(crate) use_split_gqa: bool,
    pub(crate) target_tile: bool,
    pub(crate) use_batch_moe: bool,
    pub(crate) gdn_verify_mode: Option<GdnVerifyMode>,
    pub(crate) moe_quants: (ExpertQuant, ExpertQuant),
}

/// Plain data context passed to static `FusedOp` dispatchers (zero `impl` methods, zero cycle).
#[expect(
    clippy::struct_excessive_bools,
    reason = "flat internal op dispatch context"
)]
pub(crate) struct CompiledDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) state_arena: &'a StateArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) norm_weights: &'a [DevSlice],
    pub(crate) wide_conns: &'a [[WideResConn; 2]],
    pub(crate) wide_readout_w: DevSlice,
    pub(crate) dhc_hc: &'a [[HcLayerWeights; 2]],
    pub(crate) dhc_final: DhcFinalWeights,
    pub(crate) dhc_exec: DhcExecFlags,
    pub(crate) gdn_rec_alt_addr: u64,
    pub(crate) gdn_rec_swapped: bool,
    pub(crate) layers: &'a [CompiledLayerWeights],
    pub(crate) kv: CompiledKvView<'a>,
    pub(crate) gdn_planes: Option<[usize; 2]>,
    pub(crate) mamba2_planes: Option<[usize; 2]>,
    pub(crate) qsa_k_idx_planes: &'a [usize],
    pub(crate) gdp_planes: &'a [[usize; 2]],
    pub(crate) dsa_planes: &'a [usize],
    pub(crate) ws: &'a CompiledWsSlices,
    pub(crate) nvfp4_seq: Option<&'a DenseNvfp4SeqBuf>,
    pub(crate) addrs: CompiledStaticAddrs,
    pub(crate) sparse_overrides: SparseOverrideSource<'a>,
    pub(crate) pad_k: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) batch: ExecBatch<'a>,
    pub(crate) lm_mode: CompiledLmMode,
    pub(crate) moe_pass: MoePass,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
    pub(crate) capture_aux: bool,
    pub(crate) record_gdn_replay: bool,
    pub(crate) record_gdp_snaps: bool,
    pub(crate) probe_blocks: &'a [usize],
    pub(crate) spec_rollback: Option<&'a mut GdnSpecRollback>,
    pub(crate) attn_res: Option<AttnResExecCtx<'a>>,
    pub(crate) mutable_patches: Option<&'a mut Vec<MutableDecodePatch>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnResGlobals {
    pub(crate) w: [DevSlice; 5],
    pub(crate) lm_head: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnResLayerWeights {
    pub(crate) in_norms: [DevSlice; 3],
    pub(crate) sconv: [DevSlice; 6],
    pub(crate) wk: LinearWeight,
    pub(crate) wv: LinearWeight,
    pub(crate) rel: [DevSlice; 3],
    pub(crate) rel_dims: [i32; 2],
    pub(crate) norms_q: [DevSlice; 3],
    pub(crate) ctrl: [DevSlice; 3],
}

pub(crate) type StateArenaL1Slot = (StateArenaL1Cache, HashMap<u64, Vec<u8>>);

pub(crate) struct AttnResRuntime {
    pub(crate) schedule: ScheduleSpec,
    pub(crate) block_size: usize,
    pub(crate) globals: AttnResGlobals,
    pub(crate) layers: Vec<AttnResLayerWeights>,
    pub(crate) ring_planes: Vec<CompiledQuadIds>,
    pub(crate) visit_kv_slots: Vec<usize>,
    pub(crate) h_embed_tokens: PinnedHostBuffer,
    pub(crate) h_logits_f32: PinnedHostBuffer,
    pub(crate) h_l1_stage: Option<PinnedHostBuffer>,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
    pub(crate) moe_k_eff_calls: u64,
    pub(crate) l1_slots: Vec<StateArenaL1Slot>,
}

impl AttnResRuntime {
    pub(crate) fn exec_ctx(&self) -> AttnResExecCtx<'_> {
        args!(AttnResExecCtx; globals: self.globals, layers: &self.layers, ring_planes: &self.ring_planes,
            visit_kv_slots: &self.visit_kv_slots, moe_top_p: self.moe_top_p, moe_min_k: self.moe_min_k)
    }

    pub(crate) fn fingerprint(
        &self,
        name: &str,
        cfg: &ModelConfig,
        max_ctx: usize,
    ) -> StateArenaFingerprint {
        let res = ResidualSpec::AttnRes {
            block_size: self.block_size as u32,
        };
        let dims = (max_ctx, self.ring_planes.len(), INKLING_SCONV_RING_SLOTS);
        StateArenaFingerprint::new(
            name,
            self.schedule,
            res,
            cfg,
            dims,
            (self.moe_top_p, self.moe_min_k),
        )
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WideResConn {
    pub(crate) read_w: DevSlice,
    pub(crate) write_w: DevSlice,
    pub(crate) ret_w: DevSlice,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GdpLayerWeights {
    pub(crate) wqkv: LinearWeight,
    pub(crate) w_dbg: LinearWeight,
    pub(crate) qkv_conv_w: DevSlice,
    pub(crate) a_log: DevSlice,
    pub(crate) dt_bias: DevSlice,
    pub(crate) o_norm: DevSlice,
    pub(crate) wo: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DsaLayerWeights {
    pub(crate) wqkv: LinearWeight,
    pub(crate) wo: LinearWeight,
    pub(crate) idx_q_norm_w: DevSlice,
    pub(crate) idx_q_norm_b: DevSlice,
    pub(crate) idx_k_norm_w: DevSlice,
    pub(crate) idx_k_norm_b: DevSlice,
    pub(crate) idx_wq_b: LinearWeight,
    pub(crate) idx_wk: LinearWeight,
    pub(crate) idx_weights_proj: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LatentMoeWeights {
    pub(crate) moe_layer_idx: Option<usize>,
    pub(crate) shortcut_read_w: DevSlice,
    pub(crate) shortcut_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) down_proj: LinearWeight,
    pub(crate) expert_norm: DevSlice,
    pub(crate) up_proj: LinearWeight,
    pub(crate) shared_w1: LinearWeight,
    pub(crate) shared_w2: LinearWeight,
    pub(crate) hot: HotExpertSlices,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MtpDeviceWeights {
    pub(crate) norm_e: DevSlice,
    pub(crate) norm_h: DevSlice,
    pub(crate) linear_e: LinearWeight,
    pub(crate) linear_h: LinearWeight,
    pub(crate) out_norm: DevSlice,
    pub(crate) attn_norm: DevSlice,
    pub(crate) dsa: DsaLayerWeights,
    pub(crate) ffn_norm: DevSlice,
    pub(crate) moe: LatentMoeWeights,
}

pub(crate) struct EmbeddedMtpState {
    pub(crate) w: MtpDeviceWeights,
    pub(crate) cold: OwnedLayerExperts,
    pub(crate) seq_pos: usize,
    pub(crate) ctrl: MtpAdaptiveKController,
    pub(crate) draft_k: usize,
    pub(crate) use_prompt_lookup: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GqaLayerWeights {
    pub(crate) qkv: QkvWeight,
    pub(crate) qkv_out: i32,
    pub(crate) qkv_in: i32,
    pub(crate) qkv_bias: DevSlice,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) gate: Option<LinearWeight>,
    pub(crate) gate_type: AttnGateType,
    pub(crate) o_proj: LinearWeight,
    pub(crate) o_bias: DevSlice,
    pub(crate) sinks: DevSlice,
    pub(crate) window: CompiledAttnWindow,
}

impl GqaLayerWeights {
    pub(crate) const fn qkv_as_linear(&self) -> LinearWeight {
        args!(LinearWeight; quant: self.qkv.quant, w: self.qkv.w, s: self.qkv.s,
            global_scale: self.qkv.gs[0], out_features: self.qkv_out, in_features: self.qkv_in)
    }

    pub(crate) const fn from_linear_qkv(
        qkv: LinearWeight,
        qkv_bias: DevSlice,
        o_proj: LinearWeight,
        o_bias: DevSlice,
        sinks: DevSlice,
        window: CompiledAttnWindow,
    ) -> Self {
        let z = DevSlice::null();
        args!(Self; qkv: args!(QkvWeight; quant: qkv.quant, w: qkv.w, s: qkv.s, bias: z, gs: [qkv.global_scale; 3]),
            qkv_out: qkv.out_features, qkv_in: qkv.in_features, qkv_bias: qkv_bias, q_norm: z, k_norm: z,
            gate: None, gate_type: AttnGateType::None, o_proj: o_proj, o_bias: o_bias, sinks: sinks, window: window)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SeparateMlpWeights {
    pub(crate) gate: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) down: LinearWeight,
}

impl SeparateMlpWeights {
    pub(crate) const fn linears(&self) -> [LinearWeight; 3] {
        [self.gate, self.up, self.down]
    }
    pub(crate) fn vram_bytes(&self) -> u64 {
        self.linears().iter().map(LinearWeight::vram_bytes).sum()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum DenseMlpWeights {
    Fused {
        mlp: FusedDenseMlpWeights,
        inter: i32,
    },
    Separate(SeparateMlpWeights),
    Relu2 {
        w1: LinearWeight,
        w2: LinearWeight,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaAttnWeights {
    pub(crate) q_a_proj: LinearWeight,
    pub(crate) q_a_norm: DevSlice,
    pub(crate) q_b_proj: LinearWeight,
    pub(crate) kv_a_proj: LinearWeight,
    pub(crate) qkv_a_fused: bool,
    pub(crate) kv_a_norm: DevSlice,
    pub(crate) kv_b_proj: LinearWeight,
    pub(crate) w_uk_t_q8: DevSlice,
    pub(crate) w_uk_t_sc: DevSlice,
    pub(crate) o_proj: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum TokenMixerWeights {
    None,
    Gqa(GqaLayerWeights),
    Mla(MlaAttnWeights),
    Gdn(GdnLayerWeights),
    Mamba2(Mamba2LayerWeights),
    Qsa(QsaLayerDeviceWeights),
    Gdp(GdpLayerWeights),
    Dsa(DsaLayerWeights),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeLayerWeights {
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) quants: (ExpertQuant, ExpertQuant),
    pub(crate) experts: HotExpertSlices,
    pub(crate) experts_gu_bias: DevSlice,
    pub(crate) experts_dn_bias: DevSlice,
    pub(crate) shared_mlp: Option<SeparateMlpWeights>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ChannelMixerWeights {
    None,
    Dense(DenseMlpWeights),
    Moe(MoeLayerWeights),
    LatentMoe(LatentMoeWeights),
    PackedMoe(PackedMoeLayerWeights),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledLayerWeights {
    pub(crate) token_mixer: TokenMixerWeights,
    pub(crate) channel_mixer: ChannelMixerWeights,
}

macro_rules! layer_part {
    ($fn:ident, $field:ident, $pat:path, $ret:ty, $lbl:literal) => {
        pub(crate) fn $fn(&self, l: u16) -> Result<&$ret, EngineError> {
            match self.$field {
                $pat(ref v) => Ok(v),
                _ => Err(EngineError::Runtime(format!("layer {l} missing {}", $lbl))),
            }
        }
    };
}

impl CompiledLayerWeights {
    pub(crate) fn gqa_moe(
        qkv: LinearWeight,
        o_proj: LinearWeight,
        router: (DevSlice, DevSlice),
        experts: &(ExpertQuant, HotExpertSlices),
        window: CompiledAttnWindow,
    ) -> Self {
        let z = DevSlice::null();
        Self {
            token_mixer: TokenMixerWeights::Gqa(GqaLayerWeights::from_linear_qkv(
                qkv, z, o_proj, z, z, window,
            )),
            channel_mixer: ChannelMixerWeights::Moe(args!(MoeLayerWeights;
                router_w: router.0, router_bias: router.1, quants: (experts.0, experts.0),
                experts: experts.1, experts_gu_bias: z, experts_dn_bias: z, shared_mlp: None)),
        }
    }

    layer_part!(
        gqa,
        token_mixer,
        TokenMixerWeights::Gqa,
        GqaLayerWeights,
        "GQA"
    );
    layer_part!(
        moe,
        channel_mixer,
        ChannelMixerWeights::Moe,
        MoeLayerWeights,
        "MoE"
    );
    layer_part!(
        latent_moe,
        channel_mixer,
        ChannelMixerWeights::LatentMoe,
        LatentMoeWeights,
        "LatentMoe"
    );
    layer_part!(
        packed_moe,
        channel_mixer,
        ChannelMixerWeights::PackedMoe,
        PackedMoeLayerWeights,
        "PackedMoe"
    );

    pub(crate) fn dhc_out_quant(&self) -> Option<WeightQuant> {
        match &self.token_mixer {
            TokenMixerWeights::Gdn(g) => Some(g.out.quant),
            TokenMixerWeights::Qsa(q) => Some(q.o_proj.quant),
            _ => None,
        }
    }
    pub(crate) fn push_projection_quants(&self, out: &mut Vec<WeightQuant>) {
        match self.token_mixer {
            TokenMixerWeights::None => {}
            TokenMixerWeights::Gqa(ref g) => {
                out.extend([g.qkv.quant, g.o_proj.quant]);
                out.extend(g.gate.map(|gt| gt.quant));
            }
            TokenMixerWeights::Gdn(ref g) => {
                out.extend([g.qkv.quant, g.out.quant]);
                out.extend(g.z.map(|z| z.quant));
            }
            TokenMixerWeights::Mamba2(ref m) => {
                out.extend([m.in_proj.quant, m.out_proj.quant]);
            }
            TokenMixerWeights::Qsa(ref q) => {
                out.extend([q.qkv_quant, q.o_proj.quant]);
            }
            TokenMixerWeights::Mla(ref m) => out.extend(
                [m.q_a_proj, m.kv_a_proj, m.q_b_proj, m.kv_b_proj, m.o_proj].map(|w| w.quant),
            ),
            TokenMixerWeights::Gdp(ref g) => out.extend([g.wqkv, g.w_dbg, g.wo].map(|w| w.quant)),
            TokenMixerWeights::Dsa(ref d) => out
                .extend([d.wqkv, d.wo, d.idx_wq_b, d.idx_wk, d.idx_weights_proj].map(|w| w.quant)),
        }
        match self.channel_mixer {
            ChannelMixerWeights::None | ChannelMixerWeights::PackedMoe(_) => {}
            ChannelMixerWeights::Dense(DenseMlpWeights::Fused { mlp, .. }) => {
                out.extend([mlp.gate_up_quant, mlp.down.quant]);
            }
            ChannelMixerWeights::Dense(DenseMlpWeights::Separate(ref d)) => {
                out.extend(d.linears().map(|w| w.quant));
            }
            ChannelMixerWeights::Dense(DenseMlpWeights::Relu2 { w1, w2 }) => {
                out.extend([w1.quant, w2.quant]);
            }
            ChannelMixerWeights::Moe(ref m) => out.extend(m.shared_mlp.iter().flat_map(|s| {
                s.linears()
                    .into_iter()
                    .filter(|w| w.w.addr() != 0)
                    .map(|w| w.quant)
            })),
            ChannelMixerWeights::LatentMoe(ref m) => {
                out.extend([m.down_proj, m.up_proj, m.shared_w1, m.shared_w2].map(|w| w.quant));
            }
        }
    }
    pub(crate) fn uses_w4_g32(&self) -> bool {
        let mut qs = Vec::with_capacity(8);
        self.push_projection_quants(&mut qs);
        qs.contains(&WeightQuant::W4A16G32Asym)
    }
    pub(crate) fn uses_dense_quant(&self) -> bool {
        let mut qs = Vec::with_capacity(8);
        self.push_projection_quants(&mut qs);
        qs.iter().any(|q| {
            matches!(
                q,
                WeightQuant::Mxfp8G32 | WeightQuant::Fp8E4M3 | WeightQuant::Q6K | WeightQuant::Q5K
            )
        })
    }
    pub(crate) fn uses_lowbit_dense(&self) -> bool {
        let mut qs = Vec::with_capacity(8);
        self.push_projection_quants(&mut qs);
        qs.iter().any(|q| {
            matches!(
                q,
                WeightQuant::Iq4Xs | WeightQuant::Q3K | WeightQuant::Iq3Xxs | WeightQuant::Iq3S
            )
        })
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct CompiledSlotState {
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) multimodal_spans: Vec<MultimodalSpanKey>,
    pub(crate) kv_high_water: usize,
}

#[derive(Default)]
pub(crate) struct CompiledStatePlanes {
    pub(crate) gdn: Option<[usize; 2]>,
    pub(crate) mamba2: Option<[usize; 2]>,
    pub(crate) ple: Option<usize>,
    pub(crate) qsa_k_idx: Vec<usize>,
    pub(crate) gdp: Vec<[usize; 2]>,
    pub(crate) dsa: Vec<usize>,
    pub(crate) mtp_dsa: Option<usize>,
}

pub(crate) struct CompiledMoeState {
    pub(crate) exec: Option<MoeExecutor>,
    pub(crate) top_p: f32,
    pub(crate) min_k: i32,
    pub(crate) total_layer_tokens: u64,
    pub(crate) hot_order_path: Option<PathBuf>,
}

pub(crate) struct CompiledCacheState {
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) eagle3_nvme: Option<NvmeStateCache>,
    pub(crate) h_nvme_stage: Option<PinnedHostBuffer>,
    pub(crate) h_gdp_ckpt_stage: Option<PinnedHostBuffer>,
    pub(crate) dc_box: Option<CompiledDcBoxState>,
    pub(crate) radix_prefix: RadixPrefixTree,
    pub(crate) slots: Vec<CompiledSlotState>,
    pub(crate) last_slot_argmax: Vec<Option<(usize, i32)>>,
    pub(crate) gdp_ckpt_len: usize,
    pub(crate) gdp_ckpt_bytes: Vec<u8>,
    pub(crate) mtp_ckpt_len: usize,
    pub(crate) mtp_ckpt_h_last: Vec<u8>,
}

pub(crate) struct CompiledSpecState {
    pub(crate) mtp: Option<Box<EmbeddedMtpState>>,
    pub(crate) aux: AuxCaptureBuf,
    pub(crate) gdn_rollback: Option<GdnSpecRollback>,
    pub(crate) mamba2_rollback: Option<ops::mamba2::Mamba2SpecRollback>,
    pub(crate) last_verify_pos_start: usize,
    pub(crate) last_verify_m: usize,
}

/// Unified static-program compiled engine implementing [`crate::CausalTarget`].
pub struct CompiledEngine {
    pub(crate) model_name: String,
    pub(crate) model_dir: PathBuf,
    pub(crate) effective_weight_precision: String,
    pub(crate) weight_label: &'static str,
    pub(crate) hf_fingerprint: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) program: CompiledProgram,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) vram_kv_tokens: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) prefill_plan: PrefillPlan,
    pub(crate) max_slots: usize,
    pub(crate) pad_k: usize,
    pub(crate) num_gdn_layers: usize,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) state_arena: StateArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) norm_weights: Vec<DevSlice>,
    pub(crate) wide_conns: Vec<[WideResConn; 2]>,
    pub(crate) wide_readout_w: DevSlice,
    pub(crate) dhc_hc: Vec<[HcLayerWeights; 2]>,
    pub(crate) dhc_final: DhcFinalWeights,
    pub(crate) ple: Option<Box<PleTableState>>,
    pub(crate) lm_head: Option<LmHeadDevice>,
    pub(crate) layers: Vec<CompiledLayerWeights>,
    pub(crate) kv_store: CompiledKvStore,
    pub(crate) planes: CompiledStatePlanes,
    pub(crate) ws: CompiledWsSlices,
    pub(crate) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    pub(crate) static_bufs: Vec<DeviceBuffer>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_ple_emb: Option<PinnedHostBuffer>,
    pub(crate) h_out_tok: Option<PinnedHostBuffer>,
    pub(crate) h_logits: Option<PinnedHostBuffer>,
    pub(crate) lbl_ws: Option<LblHostWorkspace>,
    pub(crate) batch_scratch: Option<BatchDecodeScratch>,
    pub(crate) bitmask_staging: GpuBitmaskStaging,
    pub(crate) gdn_rec_alt: Option<DeviceBuffer>,
    pub(crate) gdn_rec_swapped: bool,
    pub(crate) slot_tok_hist: Vec<[i32; 2]>,
    pub(crate) moe: CompiledMoeState,
    pub(crate) cache: CompiledCacheState,
    pub(crate) prefix_cache: Option<PrefixCacheManager>,
    pub(crate) spec: CompiledSpecState,
    pub(crate) slot_multimodal: Vec<Option<ActiveMultimodalState>>,
    pub(crate) step_bytes: Option<PrecomputedStepBytes>,
    pub(crate) step_tracker: EngineStepTracker,
    pub(crate) slot_trackers: Vec<Option<EngineStepTracker>>,
    pub(crate) batch_proc_cursor: Option<(Instant, RequestResourceSnapshot)>,
    pub(crate) graph_replay: CompiledGraphReplay,
    pub(crate) attn_res: Option<AttnResRuntime>,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) load_ms: f64,
}

impl CompiledEngine {
    /// Model configuration parsed from HuggingFace `config.json` or GGUF metadata.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    /// Compiled and peephole-fused static [`CompiledProgram`].
    #[must_use]
    pub const fn program(&self) -> &CompiledProgram {
        &self.program
    }
    #[must_use]
    pub(crate) const fn is_dhc(&self) -> bool {
        self.program.is_dhc()
    }
    #[must_use]
    pub(crate) const fn is_wide_res(&self) -> bool {
        self.program.is_wide_res()
    }
    /// Algebraic [`StateArena`] owning persistent KV, SWA ring, GDN, GDP, and DSA buffers.
    #[must_use]
    pub const fn state_arena(&self) -> &StateArena {
        &self.state_arena
    }
    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    /// Active hot experts pinned in VRAM per MoE layer (`0` for dense models).
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.moe.exec.as_ref().map_or(0, |m| m.runtime_meta().0)
    }
    /// Returns `true` when an embedded MTP drafter layer is loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.spec.mtp.is_some()
    }
    /// Returns the attached optional `Qwen4` 3-layer MFlashKV lookahead overlay, if loaded.
    #[must_use]
    pub fn mflashkv_overlay(&self) -> Option<&crate::kv::mflashkv::MFlashKvOverlay> {
        match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.mflashkv_overlay.as_deref(),
            _ => None,
        }
    }
    /// Returns the lock-free read-only [`PrefixCacheProbe`] for this engine.
    #[must_use]
    pub(crate) fn prefix_cache_probe(&self) -> Option<Arc<PrefixCacheProbe>> {
        self.prefix_cache.as_ref().map(PrefixCacheManager::probe)
    }
    /// Returns aggregate L1/L2 prefix cache and zero-copy COW Radix KV statistics.
    #[must_use]
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        let mut s = self
            .prefix_cache
            .as_ref()
            .map_or_else(PrefixCacheStats::default, PrefixCacheManager::stats);
        let rs = self.cache.radix_prefix.stats();
        s.radix_zero_copy_hits = rs.zero_copy_hits;
        s.radix_zero_copy_pages = rs.zero_copy_pages_matched;
        s.radix_cached_pages = rs.cached_pages;
        if let Some(pool) = self.kv_store.page_pool() {
            let ps = pool.stats();
            s.radix_shared_pages = ps.shared_pages;
            s.radix_cow_forks = ps.cow_forks;
        }
        s
    }
    /// Awaits any in-flight BCS snapshot and blocks until queued L2 NVMe writes hit disk.
    pub fn flush_nvme_cache(&mut self) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.flush_nvme();
        }
        self.cache.nvme_cache.flush();
    }
    /// Pins the calling `xedeek-gpu` thread onto CPU MoE worker affinity if MoE is active.
    pub(crate) fn pin_caller_thread(&self) {
        if let Some(moe) = self.moe.exec.as_ref() {
            moe.pin_caller_thread();
        }
    }
    /// Persists updated `XDHOT02` rankings and lifetime counts if configured.
    pub fn save_hot_order(&mut self) {
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.save_hot_order();
        }
    }
    /// Periodically persists updated `XDHOT02` counts once at least `4096` new routes occur.
    pub fn maybe_checkpoint_hot_order(&mut self) {
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.maybe_checkpoint_hot_order();
        }
    }
    pub(super) fn with_prefix_cache<R>(
        &mut self,
        f: impl FnOnce(&mut Self, &mut PrefixCacheManager) -> R,
    ) -> Option<R> {
        let mut pc = self.prefix_cache.take()?;
        let r = f(self, &mut pc);
        self.prefix_cache = Some(pc);
        Some(r)
    }
    pub(crate) fn qsa_k_idx_slot(&self, qsa_idx: usize, slot: usize) -> DevSlice {
        self.planes
            .qsa_k_idx
            .get(qsa_idx)
            .and_then(|&id| self.state_arena.slice(id, slot))
            .unwrap_or_default()
    }
    pub(crate) fn rope_addrs_slot(&self, slot: usize) -> (u64, u64) {
        let base = if self.program.is_dhc() {
            (self.ws.d_rope_cos.addr(), self.ws.d_rope_sin.addr())
        } else {
            (
                self.static_bufs
                    .first()
                    .map_or(0, DeviceBuffer::device_addr),
                self.static_bufs.get(1).map_or(0, DeviceBuffer::device_addr),
            )
        };
        self.slot_multimodal
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(base, ActiveMultimodalState::rope_addrs)
    }
    pub(crate) fn advance_slot_tok_hist(&mut self, slot: usize, toks: &[i32]) {
        if let Some(h) = self.slot_tok_hist.get_mut(slot) {
            for &t in toks {
                *h = [h[1], t];
            }
        }
    }
    pub(crate) fn set_all_working_sets_frozen(&mut self, frozen: bool) {
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.set_working_set_frozen(frozen);
        }
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            tkv.set_working_set_frozen(frozen);
        }
    }
    /// Cumulative MoE routing and EPLB residency statistics (zeroed for dense models).
    #[must_use]
    pub fn moe_runtime_stats(&self) -> CompiledMoeStats {
        let (total_routed, vram_hits, cpu_misses, eplb_promotions) = self
            .moe
            .exec
            .as_ref()
            .map_or((0, 0, 0, 0), MoeExecutor::aggregate_stats);
        args!(CompiledMoeStats; total_routed: total_routed, vram_hits: vram_hits, cpu_misses: cpu_misses,
            eplb_promotions: eplb_promotions, total_layer_tokens: self.moe.total_layer_tokens)
    }
    /// Borrows opt-in `DC-Box` state if enabled.
    #[must_use]
    pub const fn dc_box(&self) -> Option<&CompiledDcBoxState> {
        self.cache.dc_box.as_ref()
    }
    /// Active opt-in `DC-Box` sparse decoding configuration (`None` = exact).
    #[must_use]
    pub fn dc_box_config(&self) -> Option<DcBoxConfig> {
        self.cache.dc_box.as_ref().map(CompiledDcBoxState::config)
    }
    /// Spills one absorbed MLA page `[c_kv_i8, c_kv_sc, k_pe_f16]` directly to NVMe (`0 B` Host-USM).
    pub fn spill_dc_box_cold_page(
        &mut self,
        layer: usize,
        page: usize,
        planes: [&[u8]; 3],
    ) -> Result<(), EngineError> {
        self.cache
            .dc_box
            .as_mut()
            .ok_or(EngineError::InvalidKvPlan(
                "MLA cold spill requires DC-Box or zero_host_kv",
            ))?
            .spill_cold_page_direct(layer, page, planes)
    }
    /// Selects absorbed MLA cold pages via `DC-Box` and fetches non-VRAM pages via `DirectBlockIo`.
    pub fn prepare_dc_box_decode_mla(
        &mut self,
        step: (usize, usize, usize, usize),
        q_nope_abs: &[f32],
        q_pe: &[f32],
    ) -> Result<Option<MlaDcBoxSelection>, EngineError> {
        let Some(dc) = self.cache.dc_box.as_mut() else {
            return Ok(None);
        };
        self.graph_replay.invalidate();
        dc.prepare_mla_visit_slot(step, q_nope_abs, q_pe)
    }
    /// Cumulative L2 NVMe `DirectBlockIo` prefix cache hits.
    #[must_use]
    pub fn nvme_prefix_hits(&self) -> u64 {
        self.prefix_cache
            .as_ref()
            .map_or(0, PrefixCacheManager::l2_hits)
            + self.cache.nvme_cache.hits()
    }
    /// Cumulative atomic L2 NVMe prefix cache hits for EAGLE-3 if active.
    #[must_use]
    pub fn eagle3_nvme_hits(&self) -> u64 {
        self.cache
            .eagle3_nvme
            .as_ref()
            .map_or(0, NvmeStateCache::hits)
    }
    /// Borrows the Level Zero [`CompiledGraphReplay`] state.
    #[must_use]
    pub const fn graph_replay(&self) -> &CompiledGraphReplay {
        &self.graph_replay
    }
    /// Sets the live Level Zero mutable graph replay [`GraphReplayPolicy`].
    pub fn set_graph_replay_policy(&mut self, policy: GraphReplayPolicy) {
        self.graph_replay.set_policy(policy);
    }
    /// Prepares the compacted `DC-Box` sparse page table for `(visit, slot)` decode.
    pub fn prepare_dc_box_decode_visit(
        &mut self,
        visit: usize,
        slot: usize,
        pos_start: usize,
        m: usize,
        q_heads: &[f32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let Some(dc) = self.cache.dc_box.as_mut() else {
            return Ok(None);
        };
        self.graph_replay.invalidate();
        let full_pt = self.kv_store.page_table_slot(slot);
        dc.prepare_visit_slot(
            self.runtime.compute()?,
            (visit, slot, pos_start, m),
            q_heads,
            full_pt,
        )
    }
    /// Installs per-slot multimodal embeddings (1-stream or 4-stream DHC) and synthesizes M-RoPE `cos`/`sin`.
    pub fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        if slot >= self.slot_multimodal.len() || prompt_len > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "invalid multimodal slot={slot} prompt_len={prompt_len}"
            )));
        }
        if inputs.is_empty() {
            self.slot_multimodal[slot] = None;
            self.cache.slots[slot].multimodal_spans.clear();
            return Ok(());
        }
        let mut spans: Vec<MultimodalSpanKey> =
            inputs.iter().map(MultimodalEmbedding::span_key).collect();
        spans.sort_by_key(|s| s.token_offset);
        self.cache.slots[slot].multimodal_spans = spans;
        let hc_count = if self.program.is_dhc() {
            self.cfg.residual.hc_count.max(1) as usize
        } else {
            1
        };
        let shape = args!(MropeShape; prompt_len: prompt_len,
            cap_tokens: prompt_len.saturating_add(max_gen.min(4096)).clamp(prompt_len, self.max_ctx),
            half_rot: paged_rotary_dim(&self.cfg, self.num_gdn_layers) / 2, rope_theta: self.cfg.rope_theta,
            hidden_size: self.cfg.hidden_size as usize, geom: MultimodalGeometry::from_config(&self.cfg, hc_count));
        let ctx = self.runtime.context().clone();
        self.slot_multimodal[slot] = Some(ActiveMultimodalState::build(
            &ctx,
            self.runtime.compute()?,
            shape,
            inputs,
        )?);
        Ok(())
    }
    pub(crate) fn ensure_mrope_pos_slot(
        &mut self,
        slot: usize,
        end_pos: usize,
    ) -> Result<(), EngineError> {
        if self
            .slot_multimodal
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|m| end_pos > m.cap_tokens)
        {
            let (ctx, list) = (self.runtime.context().clone(), self.runtime.compute()?);
            if let Some(m) = self.slot_multimodal[slot].as_mut() {
                m.ensure_capacity(&ctx, list, end_pos)?;
            }
        }
        Ok(())
    }
    /// Configures dynamic top-p MoE truncation (`top_p = 1.0` = fixed top-k) and syncs L1 prefix state.
    pub fn set_moe_top_p(&mut self, top_p: f32, min_k: usize) {
        self.moe.top_p = top_p.clamp(0.01, 1.0);
        self.moe.min_k = min_k.clamp(1, self.cfg.moe.num_experts_per_tok.max(1) as usize) as i32;
        if let Some(ar) = self.attn_res.as_mut() {
            (ar.moe_top_p, ar.moe_min_k) = (self.moe.top_p, self.moe.min_k as usize);
            let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
            for (idx, snaps) in &mut ar.l1_slots {
                StateArenaL1Cache::evict_payloads(snaps, idx.sync_fingerprint(fp));
            }
        }
    }
    /// Resets the device dynamic-k accumulator and call counter.
    pub fn reset_moe_k_eff_stats(&mut self) -> Result<(), EngineError> {
        let Some(ar) = self.attn_res.as_mut() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        self.ws
            .d_misc
            .offset_bytes(MISC_KEFF)
            .fill_zero(&mut self.ws_arena, list, 4)?;
        list.synchronize()?;
        ar.moe_k_eff_calls = 0;
        Ok(())
    }
    /// Returns the mean effective active experts per MoE call since last reset.
    pub fn read_mean_moe_k_eff(&mut self) -> Result<f64, EngineError> {
        let tk = self.cfg.moe.num_experts_per_tok as usize;
        let Some(ar) = self
            .attn_res
            .as_ref()
            .filter(|a| a.moe_top_p < 1.0 && a.moe_min_k < tk && a.moe_k_eff_calls > 0)
        else {
            return Ok(tk as f64);
        };
        let list = self.runtime.compute()?;
        self.ws.d_misc.offset_bytes(MISC_KEFF).copy_d2h(
            &self.ws_arena,
            list,
            &mut self.h_embed_stage,
            ATTNRES_IO_KEFF_OFF,
            4,
            None,
            &[],
        )?;
        list.synchronize()?;
        let sum = *bytemuck::from_bytes::<i32>(
            &self.h_embed_stage.as_bytes()[ATTNRES_IO_KEFF_OFF..ATTNRES_IO_KEFF_OFF + 4],
        );
        Ok(f64::from(sum) / (ar.moe_k_eff_calls as f64))
    }
    pub(crate) fn reset_slot_sconv_rings(&mut self, slot: usize) -> Result<(), EngineError> {
        if self.attn_res.is_none() && self.planes.gdn.is_none() && self.planes.mamba2.is_none() {
            return Ok(());
        }
        self.state_arena
            .zero_slot_recurrent(self.runtime.compute()?, slot)?;
        if let Some(ar) = self.attn_res.as_mut() {
            let _ = ar.l1_slots[slot].0.clear_all();
            ar.l1_slots[slot].1.clear();
        }
        Ok(())
    }

    pub(crate) fn radix_requires_recurrent(&self) -> bool {
        !self
            .state_arena
            .snapshot_segments(0, 1, SnapshotMask::Full)
            .is_empty()
    }

    pub(crate) fn radix_allows_partial_tail(&self) -> bool {
        matches!(self.prefill_plan, PrefillPlan::Chunked(_))
    }

    pub(crate) fn radix_evict_for_write(
        &mut self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) {
        let need = {
            let Some(pool) = self.kv_store.page_pool() else {
                return;
            };
            match pool.required_pages_for_write(slot, write_start, new_total_tokens) {
                Ok(n) if pool.free_pages() < n => n,
                _ => return,
            }
        };
        if let Some(pc) = self.prefix_cache.as_mut() {
            let _ = pc.await_pending_snapshot();
        }
        if let Some(pool) = self.kv_store.page_pool_mut() {
            self.cache.radix_prefix.evict_lru_unpinned(pool, need);
        }
    }

    pub(crate) fn prepare_paged_write_slot(
        &mut self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<(), EngineError> {
        self.radix_evict_for_write(slot, write_start, new_total_tokens);
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.prepare_write_slot(slot, self.runtime.compute()?, write_start, new_total_tokens)?;
        }
        Ok(())
    }

    pub(crate) fn clear_radix_prefix(&mut self) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            let _ = pc.await_pending_snapshot();
        }
        if let Some(pool) = self.kv_store.page_pool_mut() {
            let _ = self.cache.radix_prefix.clear(pool);
        }
    }

    /// Publishes newly completed full 64-token KV pages of `slot` into the zero-copy Radix index.
    pub(crate) fn publish_slot_radix_pages(&mut self, slot: usize) {
        if self.radix_requires_recurrent() {
            return;
        }
        let vram_cap = self.kv_store.vram_cap_tokens(self.max_ctx);
        if let CompiledKvStore::Tiered(tkv) = &self.kv_store {
            if tkv.is_host_migrated(slot) {
                return;
            }
        }
        let Some(st) = self.cache.slots.get(slot) else {
            return;
        };
        let n_tok = st.cached_tokens.len().min(vram_cap);
        if n_tok < KV_PAGE_TOKENS {
            return;
        }
        let Some(pool) = self.kv_store.page_pool_mut() else {
            return;
        };
        let pt = pool.page_table(slot).to_vec();
        let _ = self.cache.radix_prefix.insert_prefix(
            pool,
            &st.cached_tokens[..n_tok],
            &st.multimodal_spans,
            &pt,
            RadixInsertOpts::default(),
        );
    }
}

pub(crate) fn paged_rotary_dim(cfg: &ModelConfig, num_gdn: usize) -> usize {
    if cfg.mixer.partial_rotary_dim > 0 {
        cfg.mixer.partial_rotary_dim as usize
    } else if cfg.head_dim == 256 && num_gdn > 0 {
        64
    } else {
        cfg.head_dim as usize
    }
}

#[cfg(test)]
pub(crate) use target::compute_compiled_op_bytes;

#[cfg(test)]
mod tests;
