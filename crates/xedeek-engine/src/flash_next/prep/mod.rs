//! Wave 3A host preparation modules for `Qwen3.8-Flash-Next`
//! (VRAM budgeting and real PLE tables).

pub(crate) mod budget;
pub(crate) mod ple_table;

pub use budget::{
    dhc_block_weight_bytes, estimate_vram_budget, plan_nonuniform_hot_caps, summarize_manifest_dhc,
    ManifestDhcSummary, VramBudgetEstimate, VramBudgetParams, QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS,
    VRAM_ARENA_ALIGN,
};
pub use ple_table::{
    compute_ple_global_rows, PleCache, PleCompressedFormat, PleMetaBlob, PleMmapSpan,
    PleNgramWindow, PleTableBacking, PLE_CACHE_SETS, PLE_CACHE_WAYS,
};
