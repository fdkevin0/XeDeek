//! Configuration, swap decisions, and telemetry counters for MoE expert residency.

use crate::policy::error::PolicyError;

/// Maximum supported routed experts per MoE layer.
pub const MAX_EXPERTS: usize = 512;
/// Sentinel value padding unused entries in `[num_layers * top_k]` sketches.
pub const INVALID_SKETCH_EXPERT: u16 = 0xffff;
/// Lifetime hit-count halving window in tokens (`32K`).
pub const DISK_HALVE_TOKENS: u64 = 32_768;
/// Number of tokens aggregated per prefill deduplication block.
pub const PREFILL_BLOCK_TOKENS: u32 = 4;
/// Number of 4-token blocks tracked in the trailing prefill window (`4,096` tokens).
pub const PREFILL_WINDOW_BLOCKS: u32 = 1024;
/// Maximum experts retained per layer in a persisted prefix sketch.
pub const MAX_SKETCH_EXPERTS: usize = 32;
/// Minimum adaptive swaps emitted per layer by `plan_prompt_hot_fill` on warm startups.
pub const MIN_PROMPT_FILL_SWAPS: usize = 8;
/// Minimum per-layer prompt hot-fill swap cap during cold start (unpersisted heuristic seed).
pub const COLD_START_PROMPT_FILL_MIN_SWAPS: usize = 24;
/// Recent decode hit rate below which EPLB scales up to [`COLD_START_DEEP_ROUND_SWAPS`].
pub const COLD_START_DEEP_HIT_THRESHOLD: f64 = 0.55;
/// Recent decode hit rate below which EPLB scales up to [`COLD_START_WARM_ROUND_SWAPS`].
pub const COLD_START_WARM_HIT_THRESHOLD: f64 = 0.65;
/// Global per-round EPLB swap burst cap when recent decode hit rate is `< 55%`.
pub const COLD_START_DEEP_ROUND_SWAPS: u32 = 8;
/// Global per-round EPLB swap burst cap when recent decode hit rate is in `[55%, 65%)`.
pub const COLD_START_WARM_ROUND_SWAPS: u32 = 4;

/// Computes the adaptive per-layer prompt hot-fill swap cap
/// `min(lcap / 2, (prompt_tokens / 128).max(8))`, bounded by `lcap`.
#[must_use]
pub const fn adaptive_prompt_fill_swaps(lcap: usize, prompt_tokens: usize) -> usize {
    let by_prompt = prompt_tokens / 128;
    let desired = if by_prompt > MIN_PROMPT_FILL_SWAPS {
        by_prompt
    } else {
        MIN_PROMPT_FILL_SWAPS
    };
    let half_cap = lcap / 2;
    if desired < half_cap {
        desired
    } else {
        half_cap
    }
}

/// Computes the per-layer prompt hot-fill swap budget, expanding up to `min(lcap / 2, 24)`
/// during unpersisted cold-start warmup while preserving [`adaptive_prompt_fill_swaps`] once warmed.
#[must_use]
pub const fn prompt_fill_swap_budget(
    lcap: usize,
    prompt_tokens: usize,
    is_cold_start: bool,
) -> usize {
    let base = adaptive_prompt_fill_swaps(lcap, prompt_tokens);
    if !is_cold_start {
        return base;
    }
    let half_cap = lcap / 2;
    let cold_target = if COLD_START_PROMPT_FILL_MIN_SWAPS < half_cap {
        COLD_START_PROMPT_FILL_MIN_SWAPS
    } else {
        half_cap
    };
    if base > cold_target {
        base
    } else {
        cold_target
    }
}

/// Configuration for [`ExpertResidencyTracker`](crate::policy::residency::ExpertResidencyTracker).
#[derive(Clone, Debug)]
pub struct ExpertResidencyConfig {
    /// Number of MoE layers (default `48`).
    pub num_layers: u32,
    /// Number of routed experts per layer (default `128`, `<= 512`).
    pub num_experts: u32,
    /// Default hot VRAM slot capacity per layer (default `96`).
    pub hot_capacity: u32,
    /// Optional per-layer hot VRAM slot capacities (`[num_layers]`).
    pub per_layer_hot_capacity: Vec<u32>,
    /// Decode steps between TinyLFU frequency halvings (default `384`).
    pub halve_interval: u32,
    /// Minimum decode steps between per-layer rebalance evaluations (default `6`).
    pub rebalance_interval: u32,
    /// Steps an evicted or promoted expert stays pinned against reverse swaps (default `16`).
    pub cooldown_steps: u64,
    /// Maximum swaps emitted per `plan_rebalance` call (default `2`).
    pub max_swaps_per_rebalance: usize,
    /// Multiplicative TinyLFU hysteresis ratio (`>= 1.0`, default `1.5`).
    pub hysteresis_ratio: f32,
    /// Additive minimum frequency margin for TinyLFU promotions (default `5`).
    pub min_freq_margin: u32,
}

impl Default for ExpertResidencyConfig {
    fn default() -> Self {
        Self {
            num_layers: 48,
            num_experts: 128,
            hot_capacity: 96,
            per_layer_hot_capacity: Vec::new(),
            halve_interval: 384,
            rebalance_interval: 6,
            cooldown_steps: 16,
            max_swaps_per_rebalance: 2,
            hysteresis_ratio: 1.5,
            min_freq_margin: 5,
        }
    }
}

impl ExpertResidencyConfig {
    /// Validates all residency configuration invariants.
    pub fn validate(&self) -> Result<(), PolicyError> {
        if self.num_layers == 0
            || self.num_experts == 0
            || (self.num_experts as usize) > MAX_EXPERTS
            || self.hot_capacity > self.num_experts
            || (!self.per_layer_hot_capacity.is_empty()
                && self.per_layer_hot_capacity.len() != self.num_layers as usize)
            || self.halve_interval == 0
            || self.rebalance_interval == 0
            || !self.hysteresis_ratio.is_finite()
            || self.hysteresis_ratio < 1.0
        {
            return Err(PolicyError::InvalidArgument(
                "invalid ExpertResidencyConfig",
            ));
        }
        for &cap in &self.per_layer_hot_capacity {
            if cap > self.num_experts {
                return Err(PolicyError::InvalidArgument(
                    "per_layer_hot_capacity > num_experts",
                ));
            }
        }
        Ok(())
    }
}

/// Planned or committed promotion/eviction pair for a single VRAM slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapDecision {
    /// Target MoE layer index.
    pub layer_idx: u32,
    /// Cold DDR5 expert moving into VRAM.
    pub promote_expert: u32,
    /// Hot VRAM expert moving to DDR5.
    pub evict_expert: u32,
    /// Reassigned VRAM slot index in `[0, hot_capacity)`.
    pub vram_slot: i16,
    /// Promotion score (TinyLFU or virtual frequency) at decision time.
    pub promote_freq: u16,
    /// Eviction score at decision time.
    pub evict_freq: u16,
}

/// Per-layer routing hit and promotion counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerResidencyStats {
    /// Total routed expert visits (`prefill + decode`).
    pub total_routed: u64,
    /// Total visits served from hot VRAM.
    pub vram_hits: u64,
    /// Total visits falling back to CPU DDR5.
    pub cpu_misses: u64,
    /// Swaps committed during prefill warm-up.
    pub prefill_promotions: u64,
    /// Swaps committed during decode.
    pub decode_promotions: u64,
    /// Decode visits.
    pub decode_routed: u64,
    /// Decode VRAM hits.
    pub decode_vram_hits: u64,
    /// Prefill visits.
    pub prefill_routed: u64,
    /// Prefill VRAM hits.
    pub prefill_vram_hits: u64,
    /// Count of previously-promoted hot VRAM slots later evicted.
    pub evicted_promoted_count: u64,
    /// Sum of hot VRAM hits earned by previously-promoted slots before eviction.
    pub evicted_promoted_hits_sum: u64,
}

impl LayerResidencyStats {
    /// Overall VRAM hit rate in `[0.0, 1.0]`.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        ratio(self.vram_hits, self.total_routed)
    }
}

fn ratio(num: u64, den: u64) -> f64 {
    if den > 0 {
        (num as f64) / (den as f64)
    } else {
        0.0
    }
}
