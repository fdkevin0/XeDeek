//! Pure Safe Rust inference engine for XeDeek (`#![forbid(unsafe_code)]`).
//!
//! Covers host preparation (`policy`, `kv::paged`, `kv::nvme`, `arena_upload`, `prefix_cache`,
//! `spec_driver`) and heterogeneous Intel Arc Level Zero GPU + CPU MoE execution across
//! `compiled` and offline `cpu_ref`.
//!
//! # Example
//!
//! ```
//! use xedeek_core::ModelConfig;
//! use xedeek_engine::{estimate_vram_budget, VramBudgetParams};
//!
//! let cfg = ModelConfig::qwen38_flash_next();
//! let params = VramBudgetParams::mixed_w3_gu_w4_dn(15 * 1024 * 1024 * 1024);
//! let est = estimate_vram_budget(&cfg, &params)?;
//! assert!(est.recommended_hot_cap >= 115);
//! assert!(est.fixed_vram_bytes > 0);
//! # Ok::<(), xedeek_engine::EngineError>(())
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

#[path = "device/arena_upload.rs"]
pub(crate) mod arena_upload;
#[path = "models/builder.rs"]
pub mod builder;
pub(crate) mod causal_actor;
pub(crate) mod causal_target;
#[path = "device/constrained_sampler.rs"]
pub(crate) mod constrained_sampler;
pub(crate) mod drafters;
pub mod embedding;
#[path = "device/gdn.rs"]
pub(crate) mod gdn;
pub mod kv;
#[path = "device/linear_dispatch.rs"]
pub(crate) mod linear_dispatch;
#[path = "device/lm_head.rs"]
pub(crate) mod lm_head;
#[path = "device/model_loader.rs"]
pub(crate) mod model_loader;
pub(crate) mod models;
pub(crate) mod moe;
#[path = "device/multimodal.rs"]
pub(crate) mod multimodal;
pub(crate) mod ple;
pub mod policy;
pub(crate) mod prefix_cache;
pub(crate) mod spec_driver;
#[path = "device/state/mod.rs"]
pub mod state;
pub(crate) mod telemetry;

pub use models::{compiled, cpu_ref};

pub use builder::{
    apply_spec_override, effective_spec_enabled, normalize_optional_path,
    resolve_effective_draft_path, EngineBuildConfig, EngineBuilder, EngineRuntimeDefaults,
};
pub use causal_actor::{CompiledRunner, ManagedCausalEngine};
pub use causal_target::{
    CachedParityOutput, CausalTarget, CustomSpecOutput, CustomSpecRunOutcome, DevSlice,
    ParityOutput, PrefixRestore, SpeculativeStats, MAX_VERIFY_M,
};
pub use embedding::{finalize_embedding, CpuEmbeddingEngine};
pub use kv::cold_store::{
    ColdBlockKey, ColdBlockRequest, ColdBlockStore, ColdPageGeometry, ColdStoreStats, DcBoxLayout,
    PlannedIoBlock, PreIoReadPlan, ResolvedBlockSource,
};
pub use kv::cpu_flash::{
    eval_cold_block_store_attention, merge_hot_and_cold_attention, HostPagedKvLayer,
};
pub use kv::dc_box::{
    compact_sparse_page_table, expand_and_coalesce_spans, select_pages_dual_channel, BankId,
    CoalescedPageRun, CoalescedSpanPlan, CompactedSparsePageTable, DcBoxColdArchive, DcBoxConfig,
    DcBoxIndex, DcBoxPageGeometry, DcBoxSelectionStats, L4WorkingSetConfig, SparseWorkingSet,
    StaggeredL4WorkingSet, TokenSpan, WorkingSetLayerStats,
};
pub use kv::mflashkv::{MFlashKvOverlay, MFlashKvOverlayLayer, MFLASHKV_LOOKAHEAD_LAYERS};
pub use kv::paged::{KvPageLayout, KvSlotAllocator};
pub use kv::tiered::{
    gather_host_kv_tokens, host_sparse_kv_vram_cap_for_layers, HostSparseKvPlan,
    HostSparseKvSlotCache, LookaheadReapOutcome, LookaheadTriggerOutcome, QsaLookaheadScheduler,
    QsaLookaheadStats, SparseSlotCacheStats, HOST_SPARSE_KV_VRAM_CAP_TOKENS,
};
pub use kv::{build_checkpoints, KV_PAGE_TOKENS};
pub use linear_dispatch::cpu_dense::{
    CpuDenseOffload, HostDenseMlpBlock, HostGateUpWeight, HostLinearWeight,
};
pub use linear_dispatch::{LinearOutDType, LinearWeight, QuantLinearCaps, WeightQuant};
pub use model_loader::flash_budget::{
    dhc_block_weight_bytes, estimate_vram_budget, summarize_manifest_dhc, ManifestDhcSummary,
    VramBudgetEstimate, VramBudgetParams, VRAM_ARENA_ALIGN,
};
pub use models::compiled::ops::dhc_exec::{LogitReadout, SingleTokenDecodeOpts, SingleTokenPhase};
pub use models::compiled::{CompiledEngine, CompiledLoadOptions, PrefillParityMode};
pub use moe::{MAX_PCIE_MISSES, PREFILL_CHUNK_M};
pub use ple::table::{
    compute_ple_global_rows, PleCache, PleCompressedFormat, PleMetaBlob, PleMmapSpan,
    PleNgramWindow, PleTableBacking,
};
pub use policy::host_memory::{ColdExpertBackingOverride, PLE_CACHE_SETS, PLE_CACHE_WAYS};
pub use policy::{
    compute_auto_vram_cap_bytes, plan_nonuniform_hot_caps, resolve_vram_bandwidth_gb_s,
    CALIBRATED_MIN_VRAM_RESERVE_BYTES, DEFAULT_VRAM_HEADROOM_BYTES, MIN_VRAM_DRIVER_RESERVE_BYTES,
};
pub use prefix_cache::radix::{
    RadixBlockKey, RadixInsertOpts, RadixMatch, RadixPrefixStats, RadixPrefixTree, RadixQuery,
    RecurrentCheckpoint,
};
pub use prefix_cache::{PrefixCacheProbe, PrefixCacheStats, RewindKeepConfig};
pub use spec_driver::{
    CoupledSampler, CoupledSamplingMode, PenaltyHistoryRing, Philox4x32, SpecContinuation,
};

/// Unified token-budget continuous-batching scheduler (`SlotPool`, `StepBatch`, `DraftPolicy`).
pub mod scheduler {
    pub use crate::causal_actor::slot_pool::{
        finish_pending, BatchSlotBackend, DecodeBatchItem, DraftPolicy, DraftProposal,
        PendingRequest, PromptLookupSlotDrafter, SlotDrafter, SlotPool, StepBatch, StepItem,
        StepItemKind, TokenBudget, CB_PREFILL_CHUNK_M,
    };
}

/// Public speculative decoding configuration and embedded MTP decoder exports.
pub mod spec_decode {
    pub use crate::causal_target::{
        parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
    };
    pub use crate::drafters::mtp::SpeculativeDecoder;
}
pub use telemetry::{OpClass, OpProfileEntry, OpProfileReport, PleCacheStats};
pub use xedeek_model_io::PleRamQuant;

use crate::kv::KvError;
use crate::policy::PolicyError;
use thiserror::Error;
use xedeek_core::CoreError;
use xedeek_cpu::CpuMoeError;
use xedeek_gpu::L0Error;
use xedeek_model_io::HfError;
use xedeek_sys::SysError;

/// Unified error returned by `xedeek-engine` routines.
#[derive(Debug, Error)]
pub enum EngineError {
    /// Core configuration, quantization, or layout error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// OS primitive error (`mmap`, `O_DIRECT`, `SpinPool`, `XdgPaths`).
    #[error(transparent)]
    Sys(#[from] SysError),

    /// HuggingFace Safetensors loading, parsing, or weight packing error.
    #[error(transparent)]
    Hf(#[from] HfError),

    /// GPU runtime, memory, or kernel dispatch error.
    #[error(transparent)]
    L0(#[from] L0Error),

    /// CPU AVX-512 cold MoE execution error.
    #[error(transparent)]
    CpuMoe(#[from] CpuMoeError),

    /// KV cache subsystem error.
    #[error(transparent)]
    Kv(#[from] KvError),

    /// Policy / residency / PLE quant error.
    #[error(transparent)]
    Policy(#[from] PolicyError),

    /// Host I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid budget or hot-capacity planning configuration.
    #[error("invalid budget configuration: {0}")]
    InvalidBudget(&'static str),

    /// Malformed Dynamic Hyper-Connections parameters or dimensions.
    #[error("invalid DHC configuration: {0}")]
    InvalidDhc(&'static str),

    /// Malformed PLE metadata or out-of-bounds PLE N-gram table access.
    #[error("invalid PLE data: {0}")]
    InvalidPle(&'static str),

    /// Invalid paged KV or GDN recurrent state layout/allocation request.
    #[error("invalid paged KV/GDN plan: {0}")]
    InvalidKvPlan(&'static str),

    /// Sparse KV slot cache invariant violation or capacity exhaustion.
    #[error("sparse KV slot cache error: {0}")]
    SparseSlotCache(&'static str),

    /// Invalid caller-supplied request or runtime parameter.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Cached prefix covering skipped multimodal images was evicted before execution.
    #[error("cached multimodal prefix evicted: required {required} tokens, restored {actual}")]
    MultimodalPrefixEvicted {
        /// End offset of the furthest `CachedPrefixSkip` span.
        required: usize,
        /// Actual prefix length restored from L1/L2 cache.
        actual: usize,
    },

    /// Model configuration or runtime execution error.
    #[error("engine runtime error: {0}")]
    Runtime(String),
}

impl EngineError {
    /// Converts into [`xedeek_runtime::api::InferenceError`] for HTTP/SSE server integration.
    #[must_use]
    pub fn into_server_error(self) -> xedeek_runtime::api::InferenceError {
        match self {
            Self::InvalidBudget(msg)
            | Self::InvalidDhc(msg)
            | Self::InvalidPle(msg)
            | Self::InvalidKvPlan(msg)
            | Self::Kv(KvError::InvalidPlan(msg)) => {
                xedeek_runtime::api::InferenceError::InvalidRequest(msg.into())
            }
            Self::InvalidInput(msg) => xedeek_runtime::api::InferenceError::InvalidRequest(msg),
            Self::MultimodalPrefixEvicted { required, actual } => {
                xedeek_runtime::api::InferenceError::MultimodalPrefixEvicted { required, actual }
            }
            other => xedeek_runtime::api::InferenceError::Execution(other.to_string()),
        }
    }
}

/// Computes decode throughput (`tok/s`) using the standard inter-token denominator
/// `(gen_tokens - 1) / decode_s` (matching `1000.0 / tpot_ms`), returning `0.0` when
/// `gen_tokens <= 1` or `decode_ms <= 0.0`.
#[must_use]
pub fn compute_decode_tok_s(gen_tokens: usize, decode_ms: f64) -> f64 {
    if gen_tokens > 1 && decode_ms > 0.0 {
        ((gen_tokens - 1) as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod decode_tok_s_tests {
    use xedeek_runtime::api::GenMetrics;

    use crate::causal_target::{fill_custom_spec, CustomSpecOutput, SpeculativeStats};
    use crate::compute_decode_tok_s;

    #[test]
    fn compute_decode_tok_s_uses_gen_minus_one_denominator() {
        assert_eq!(compute_decode_tok_s(0, 1000.0), 0.0);
        assert_eq!(compute_decode_tok_s(1, 1000.0), 0.0);
        assert_eq!(compute_decode_tok_s(10, 0.0), 0.0);
        assert!((compute_decode_tok_s(2, 500.0) - 2.0).abs() < 1e-12);
        assert!((compute_decode_tok_s(129, 1000.0) - 128.0).abs() < 1e-12);
    }

    #[test]
    fn spec_metric_fillers_standardize_tok_s_to_gen_minus_one() {
        let stats = SpeculativeStats {
            decode_ms: 1000.0,
            verify_rounds: 4,
            total_emitted: 17,
            ..Default::default()
        };

        let mut metrics = GenMetrics::default();
        fill_custom_spec(
            &mut metrics,
            CustomSpecOutput {
                generated: (0..17).collect(),
                stats,
                cache_tier: 0,
                cached_tokens: 0,
                restore_ms: 0.0,
            },
        );
        assert!((metrics.tok_s - 16.0).abs() < 1e-12);
    }
}
