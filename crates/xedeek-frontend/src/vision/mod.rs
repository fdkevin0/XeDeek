//! Pure safe-Rust CPU Vision Encoder for ViT multimodal models.
//!
//! Runs the full 27-layer ViT backbone and 2x2 spatial patch merger on CPU using
//! multi-threaded tiled SGEMM (`rayon`) with **0 B GPU VRAM**, plus
//! pure helpers for `smart_resize` and re-exported M-RoPE / [`VisionEmbedding`] PODs.

mod cache;
mod config;
mod encoder;
mod error;
mod pool;

pub use cache::{
    VisionCacheKey, VisionCacheStats, VisionEmbeddingCache, DEFAULT_VISION_CACHE_MAX_BYTES,
    DEFAULT_VISION_CACHE_MAX_ENTRIES,
};
pub use config::{smart_resize, VisionConfig};
pub use encoder::{inspect_image_header, vision_content_hash, CpuVisionEncoder, ImageHeaderMeta};
pub use error::VisionError;
pub use pool::VisionThreadPool;
pub use xedeek_core::mrope::{
    build_mrope_position_ids, contiguous_mrope_axis_map, interleaved_mrope_axis_map,
    mrope_axis_map, MropeAxis, MropePositionIds, MropeSegment, VisionEmbedding,
    QWEN4_MROPE_SECTION,
};
