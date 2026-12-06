//! Pure Safe Rust inference policy engines for XeDeek:
//! - [`AdaptiveKController`]: online Huber-RLS calibrated speculative draft length controller.
//! - [`DFlash2PathSelector`], [`ChainLookupIndex`], [`DFlash2RingKvLayout`], [`DFlash2FactoredRope`]:
//!   DFlash2 draft verification pruning, bilinear path DP, ring KV, and 2D factored RoPE.
//! - [`ExpertResidencyTracker`] & waterfill planners: TinyLFU MoE hot/cold residency management.
//! - [`HeterogeneousMakespanPlanner`]: CPU/GPU expert wave makespan optimizer.
//! - [`PromptLookupIndex`]: zero-VRAM 4-gram suffix drafter.
//! - [`PleNgramReader`]: bounds-checked W4A16 PLE N-gram table reader with 8-way cache.
//!
//! Enforces `#![forbid(unsafe_code)]`.
//!
//! # Example
//!
//! ```
//! use xedeek_engine::policy::{
//!     AdaptiveKConfig, AdaptiveKController, AdaptiveKMode,
//!     DFlash2RingKvLayout, ExpertResidencyConfig, ExpertResidencyTracker,
//! };
//!
//! let mut ak = AdaptiveKController::new(AdaptiveKConfig {
//!     mode: AdaptiveKMode::Calibrated,
//!     base_k: 4,
//!     ..Default::default()
//! });
//! ak.observe_neural_round(4, 4, 2.0, 60.0, true);
//! assert_eq!(ak.current_k(), 7);
//!
//! let ring = DFlash2RingKvLayout::create(262_144, 2048).unwrap();
//! assert_eq!(ring.effective_window(), 2048);
//!
//! let tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
//!     num_layers: 1,
//!     num_experts: 32,
//!     hot_capacity: 8,
//!     ..Default::default()
//! }).unwrap();
//! assert_eq!(tracker.slot_of(0, 0).unwrap(), 0);
//! assert_eq!(tracker.slot_of(0, 8).unwrap(), -1);
//! ```

pub mod adaptive_k;
pub mod dflash2_draft_policy;
pub mod dflash2_ring_kv;
pub mod dflash2_selector;
pub mod dflash2_stochastic;
pub mod error;
pub mod makespan;
mod ngram_ring;
pub mod ple;
pub mod prompt_lookup;
pub mod residency;

pub use adaptive_k::{AdaptiveKConfig, AdaptiveKController, AdaptiveKMode, MedianRing};
pub use dflash2_draft_policy::{
    topk_softmax_prob, truncate_draft_by_confidence, ChainLookupIndex, CHAIN_DEFAULT_MIN_MATCH_LEN,
    CHAIN_HIST_CAP,
};
pub use dflash2_ring_kv::{
    DFlash2FactoredRope, DFlash2RingKvLayout, DFLASH2_DEFAULT_RING_CAP, DFLASH2_ROPE_BLOCK_MASK,
    DFLASH2_ROPE_BLOCK_SHIFT, DFLASH2_ROPE_BLOCK_SIZE,
};
pub use dflash2_selector::{
    DFlash2PathSelector, DFlash2SelectionResult, DFLASH2_SELECTOR_MAX_STEPS,
    DFLASH2_SELECTOR_MAX_TOP_K,
};
pub use dflash2_stochastic::{
    dflash2_step_concentration, dflash2_survival_cutoff, sample_dflash2_stochastic_draft,
    topk_token_unary_prob, DraftDistribution, DraftStepSampler,
};
pub use error::PolicyError;
pub use makespan::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork,
    HeterogeneousMakespanPlanner, Placement, StageCalibration, TopologyMemory,
};
pub use ple::{
    dequantize_ple_w4a16_row, pack_ple_w4a16_row, ple_grouped_rms_norm, PleCacheStats,
    PleNgramConfig, PleNgramReader, PLE_CACHE_WAYS,
};
pub use prompt_lookup::{PromptLookupIndex, PROMPT_LOOKUP_HIST_CAP};
pub use residency::{
    compute_auto_l2_prefix_cache_bytes, compute_greedy_waterfill_caps, compute_l3_prefetch_experts,
    compute_mem_derived_floors, compute_nonuniform_layer_caps, parse_sysfs_cache_size_bytes,
    ExpertResidencyConfig, ExpertResidencyTracker, LayerResidencyStats, SwapDecision,
};
