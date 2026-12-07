//! Hybrid VRAM <-> DDR5 MoE expert residency tracking and layer water-filling.

pub mod config;
mod layer;
mod swap;
pub mod tinylfu;
pub mod waterfill;

pub use config::{
    adaptive_prompt_fill_swaps, prompt_fill_swap_budget, ExpertResidencyConfig,
    LayerResidencyStats, SwapDecision, COLD_START_DEEP_HIT_THRESHOLD, COLD_START_DEEP_ROUND_SWAPS,
    COLD_START_PROMPT_FILL_MIN_SWAPS, COLD_START_WARM_HIT_THRESHOLD, COLD_START_WARM_ROUND_SWAPS,
    DISK_HALVE_TOKENS, INVALID_SKETCH_EXPERT, MAX_EXPERTS, MAX_SKETCH_EXPERTS,
    MIN_PROMPT_FILL_SWAPS, PREFILL_BLOCK_TOKENS, PREFILL_WINDOW_BLOCKS,
};
pub use tinylfu::ExpertResidencyTracker;
pub use waterfill::{
    compute_auto_l2_prefix_cache_bytes, compute_greedy_waterfill_caps, compute_l3_prefetch_experts,
    compute_mem_derived_floors, compute_nonuniform_layer_caps, parse_sysfs_cache_size_bytes,
};
