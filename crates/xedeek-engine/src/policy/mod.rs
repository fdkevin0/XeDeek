//! Pure Safe Rust inference policy engines for XeDeek (`#![forbid(unsafe_code)]`).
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
//! assert_eq!(ak.select_k(7), 7);
//!
//! let ring = DFlash2RingKvLayout::create(262_144, 2048).unwrap();
//! assert_eq!(ring.kv_ring_cap, 2048);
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

use half::f16;
use thiserror::Error;

pub mod adaptive_k;
pub mod dflash2;
pub(crate) mod eplb;
pub mod host_memory;
pub(crate) mod hot_order;
pub mod makespan;
pub mod residency;
pub mod spec_gate;
pub mod spec_roofline;

pub use adaptive_k::{AdaptiveKConfig, AdaptiveKController, AdaptiveKMode, MedianRing};
pub use dflash2::{
    dflash2_step_concentration, dflash2_survival_cutoff, sample_dflash2_stochastic_draft,
    topk_softmax_prob, topk_token_unary_prob, truncate_draft_by_confidence, ChainLookupIndex,
    DFlash2FactoredRope, DFlash2PathSelector, DFlash2RingKvLayout, DFlash2SelectionResult,
    DraftStepSampler, PromptLookupIndex, CHAIN_DEFAULT_MIN_MATCH_LEN, CHAIN_HIST_CAP,
    DFLASH2_SELECTOR_MAX_STEPS, DFLASH2_SELECTOR_MAX_TOP_K, PROMPT_LOOKUP_HIST_CAP,
};
pub use makespan::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork,
    HeterogeneousMakespanPlanner, Placement, StageCalibration, TopologyMemory,
};
pub use residency::{
    compute_greedy_waterfill_caps, compute_nonuniform_layer_caps, plan_nonuniform_hot_caps,
    ExpertResidencyConfig, ExpertResidencyTracker, LayerResidencyStats, SwapDecision,
    QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS,
};
pub use spec_gate::{SpecGatePlan, SpecGateState, SpecRuntimeGate, SpecRuntimeGateConfig};
pub use spec_roofline::{
    estimate_active_and_total_bytes, estimate_active_and_total_bytes_for_dtype,
    evaluate_spec_roofline, SpecRooflineInput, SpecRooflineVerdict, SpecStrategy,
    DEFAULT_VRAM_BANDWIDTH_GB_S,
};

/// 1 MiB in bytes (`1024 * 1024`).
pub const VRAM_MIB: usize = 1024 * 1024;
/// Default headroom subtracted from probed free VRAM (`900 MiB`).
pub const DEFAULT_VRAM_HEADROOM_BYTES: usize = 900 * VRAM_MIB;
/// Hard safety reserve below total VRAM for uncalibrated auto-probing (`768 MiB`).
pub const MIN_VRAM_DRIVER_RESERVE_BYTES: usize = 768 * VRAM_MIB;
/// Relaxed hard safety reserve when using a calibrated/explicit cap (`384 MiB`).
pub const CALIBRATED_MIN_VRAM_RESERVE_BYTES: usize = 384 * VRAM_MIB;

/// Computes the effective VRAM cap for hot-expert auto-sizing from probed free/total VRAM.
#[must_use]
pub fn compute_auto_vram_cap_bytes(
    free_vram_bytes: usize,
    global_mem_bytes: usize,
    headroom_bytes: usize,
    explicit_vram_cap_bytes: usize,
    extra_reserve_bytes: usize,
) -> usize {
    let mut cap = explicit_vram_cap_bytes;
    if cap == 0 {
        cap = free_vram_bytes.saturating_sub(headroom_bytes);
        if global_mem_bytes > 0 {
            cap = cap.min(global_mem_bytes.saturating_sub(MIN_VRAM_DRIVER_RESERVE_BYTES));
        }
    } else if global_mem_bytes > 0 {
        // Explicit/calibrated caps already include their safety margin; clamp only at `global_mem_bytes`.
        cap = cap.min(global_mem_bytes);
    }
    cap.saturating_sub(extra_reserve_bytes)
}

/// Computes the effective VRAM cap for a device given headroom, optional override, and extra reserve.
#[must_use]
pub(crate) fn device_vram_cap(
    total_vram_bytes: u64,
    headroom_bytes: usize,
    cap_override: Option<u64>,
    extra_reserve_bytes: u64,
) -> u64 {
    let to_usize = |b| usize::try_from(b).unwrap_or(usize::MAX);
    let global_mem = to_usize(total_vram_bytes);
    compute_auto_vram_cap_bytes(
        global_mem,
        global_mem,
        headroom_bytes,
        cap_override.map_or(0, to_usize),
        to_usize(extra_reserve_bytes),
    ) as u64
}

/// Errors returned by policy validation, DFlash2 selection, makespan planning,
/// TinyLFU residency tracking, and PLE N-gram table loading.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum PolicyError {
    /// Invalid `--adaptive-k` mode string.
    #[error("invalid adaptive-k mode (expected off|streak|calibrated): {0:?}")]
    InvalidAdaptiveKMode(String),
    /// Invalid configuration or input dimensions.
    #[error("invalid configuration or argument: {0}")]
    InvalidArgument(&'static str),
    /// Index out of bounds for layer, head, or row.
    #[error("index out of range: {0}")]
    OutOfRange(&'static str),
    /// Swap state machine conflict (`begin_swap`/`finish_swap`/`commit_swap`).
    #[error("invalid residency state transition: {0}")]
    InvalidState(&'static str),
    /// PLE N-gram table is not attached or smaller than expected.
    #[error("PLE N-gram table error: {0}")]
    PleTable(&'static str),
    /// Underlying filesystem I/O failure when loading a PLE N-gram table.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Dequantizes one symmetric W4A16 PLE row into `dst`.
pub fn dequantize_ple_w4a16_row(
    src: &[u8],
    dst: &mut [f32],
    row_dim: u32,
    group_size: u32,
) -> Result<(), PolicyError> {
    if row_dim == 0
        || !row_dim.is_multiple_of(2)
        || group_size == 0
        || !group_size.is_multiple_of(2)
        || !row_dim.is_multiple_of(group_size)
    {
        return Err(PolicyError::InvalidArgument(
            "dequantize_ple_w4a16_row: invalid row_dim or group_size",
        ));
    }
    let (dim, gs) = (row_dim as usize, group_size as usize);
    let num_groups = dim / gs;
    if dst.len() < dim || src.len() < dim / 2 + num_groups * 2 {
        return Err(PolicyError::InvalidArgument(
            "dequantize_ple_w4a16_row: slice shorter than expected",
        ));
    }
    let (nibble_src, scale_src) = src.split_at(dim / 2);
    for g in 0..num_groups {
        let s =
            f16::from_bits(u16::from_le_bytes([scale_src[g * 2], scale_src[g * 2 + 1]])).to_f32();
        let out = &mut dst[g * gs..(g + 1) * gs];
        let byte_base = (g * gs) >> 1;
        for i in (0..gs).step_by(2) {
            let packed = nibble_src[byte_base + (i >> 1)];
            out[i] = (i32::from(packed & 0x0f) - 8) as f32 * s;
            out[i + 1] = (i32::from((packed >> 4) & 0x0f) - 8) as f32 * s;
        }
    }
    Ok(())
}
