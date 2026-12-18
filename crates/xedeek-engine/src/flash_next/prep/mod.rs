//! Wave 3A host preparation modules for `Qwen3.8-Flash-Next`
//! (VRAM budgeting, DHC parsing, real PLE tables, paged KV, and sparse slot cache).

pub(crate) mod budget;
pub(crate) mod dhc;
pub(crate) use crate::policy::hot_order;
pub(crate) mod kv_paged;
pub(crate) mod moe_exec;
pub(crate) mod moe_packs;
pub(crate) mod ple_table;
pub(crate) mod qsa_cold_pool;
pub(crate) mod sparse_slot_cache;

pub use budget::{
    compute_auto_vram_cap_bytes, dhc_block_weight_bytes, estimate_vram_budget,
    host_sparse_kv_vram_cap_for_layers, plan_nonuniform_hot_caps, summarize_manifest_dhc,
    ManifestDhcSummary, VramBudgetEstimate, VramBudgetParams, CALIBRATED_MIN_VRAM_RESERVE_BYTES,
    DEFAULT_VRAM_HEADROOM_BYTES, HOST_SPARSE_KV_VRAM_CAP_TOKENS, MAX_PCIE_MISSES, MAX_VERIFY_M,
    MIN_VRAM_DRIVER_RESERVE_BYTES, PREFILL_CHUNK_M, QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS,
    VRAM_ARENA_ALIGN,
};
pub use dhc::DEFAULT_HC_PARAMS;
pub use kv_paged::{
    GdnStateLayout, HostSparseKvPlan, KvPageLayout, KvSlotAllocator, StateArenaPlan,
    GDN_CONV_HISTORY_TAPS, KV_PAGE_TOKENS,
};
pub use ple_table::{
    compute_ple_global_rows, PleCache, PleCacheStats, PleCompressedFormat, PleMetaBlob,
    PleMmapSpan, PleNgramWindow, PleTableBacking, PLE_CACHE_SETS, PLE_CACHE_WAYS,
};
pub use sparse_slot_cache::{gather_host_kv_tokens, HostSparseKvSlotCache, SparseSlotCacheStats};
