//! Safe host-side PLE (Per-Layer Embedding) N-gram table reader.

pub mod quant;
pub mod reader;

pub use quant::{
    dequantize_ple_w4a16_row, pack_ple_w4a16_row, ple_grouped_rms_norm, PleCacheStats,
    PleNgramConfig, PLE_CACHE_WAYS,
};
pub use reader::PleNgramReader;
