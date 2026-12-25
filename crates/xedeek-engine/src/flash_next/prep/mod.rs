//! Wave 3A host preparation modules for `Qwen3.8-Flash-Next`
//! (VRAM budgeting, real PLE tables, paged KV, and sparse slot cache).

pub(crate) mod budget;
pub(crate) mod kv_paged;
pub(crate) mod ple_table;
pub(crate) mod qsa_cold_pool;
pub(crate) mod sparse_slot_cache;

pub use budget::{
    dhc_block_weight_bytes, estimate_vram_budget, host_sparse_kv_vram_cap_for_layers,
    plan_nonuniform_hot_caps, summarize_manifest_dhc, ManifestDhcSummary, VramBudgetEstimate,
    VramBudgetParams, HOST_SPARSE_KV_VRAM_CAP_TOKENS, QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS,
    VRAM_ARENA_ALIGN,
};
pub use kv_paged::{HostSparseKvPlan, KvPageLayout, KvSlotAllocator, KV_PAGE_TOKENS};
pub use ple_table::{
    compute_ple_global_rows, PleCache, PleCacheStats, PleCompressedFormat, PleMetaBlob,
    PleMmapSpan, PleNgramWindow, PleTableBacking, PLE_CACHE_SETS, PLE_CACHE_WAYS,
};
pub use sparse_slot_cache::{gather_host_kv_tokens, HostSparseKvSlotCache, SparseSlotCacheStats};
