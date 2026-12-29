//! Error types returned by the CPU vision encoder and geometry helpers.

use thiserror::Error;

/// Errors returned by [`crate::vision::CpuVisionEncoder`] and vision geometry helpers.
#[derive(Debug, Error)]
pub enum VisionError {
    /// Underlying filesystem I/O failure while reading weights.
    #[error("failed to read vision weights: {0}")]
    Io(#[from] std::io::Error),
    /// HuggingFace Safetensors loading or parsing failure.
    #[error("failed to load safetensors weights: {0}")]
    Hf(#[from] xedeek_model_io::HfError),
    /// Image decoding failure (unsupported or corrupt PNG/JPEG/WebP).
    #[error("failed to decode image: {0}")]
    ImageDecode(#[from] image::ImageError),
    /// Required weight tensor is missing from the safetensors file.
    #[error("missing vision tensor `{0}`")]
    MissingTensor(String),
    /// Tensor shape does not match [`crate::vision::VisionConfig`].
    #[error("tensor `{name}` shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Tensor key name.
        name: String,
        /// Expected dimensions.
        expected: Vec<usize>,
        /// Actual dimensions in file.
        actual: Vec<usize>,
    },
    /// Invalid vision or resize configuration parameter.
    #[error("invalid vision configuration: {0}")]
    InvalidConfig(String),
    /// Input image has zero width/height or invalid byte length.
    #[error("invalid image dimensions {height}x{width}")]
    InvalidImageDimensions {
        /// Image height in pixels.
        height: usize,
        /// Image width in pixels.
        width: usize,
    },
    /// Input image aspect ratio exceeds Qwen-VL limit (200:1).
    #[error("aspect ratio {ratio:.2} for {height}x{width} exceeds maximum 200.0")]
    AspectRatioTooLarge {
        /// Image height in pixels.
        height: usize,
        /// Image width in pixels.
        width: usize,
        /// Computed `max(h, w) / min(h, w)`.
        ratio: f64,
    },
    /// Invalid `grid_thw` for spatial merge.
    #[error("invalid grid_thw {grid_thw:?} for spatial_merge_size {spatial_merge_size}")]
    InvalidGrid {
        /// Raw `[T, H, W]` patch grid.
        grid_thw: [u32; 3],
        /// Spatial merge divisor.
        spatial_merge_size: u32,
    },
    /// Vision encoding was cooperatively cancelled before completion.
    #[error("vision encoding cancelled")]
    Cancelled,
    /// Failed to construct the dedicated vision thread pool.
    #[error("failed to build vision thread pool: {0}")]
    ThreadPoolBuild(String),
}
