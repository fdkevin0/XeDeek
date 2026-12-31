//! Pure Safe Rust stateless core contracts for XeDeek: model configs, quantization layouts, RoPE/M-RoPE, and multimodal PODs.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

// --- Core Model, Quantization, Multimodal & Utility Modules ---
pub mod arch;
pub mod config;
pub mod dc_box_config;
pub mod error;
pub mod model_registry;
pub mod mrope;
pub mod presets_model;
pub mod probe;
pub mod quant;
pub mod roles;
pub mod rope;
pub mod util;

// Core re-exports
pub use arch::{BackendCapabilities, DraftSupport, EffectiveCapabilities, StructuralCapabilities};
pub use config::{
    AttnBias, DFlash2Config, Mamba2Config, ModelConfig, ModelFamily, MoeConfig, MtpConfig,
    NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind, NemotronHLayerKind,
    ResidualConfig, TokenMixerConfig, EAGLE3_MAX_AUX_LAYERS, IMAGE_PAD_TOKEN_ID,
    NEMOCHONK_MAX_BLOCKS, NEMOTRON_H_MAX_LAYERS,
};
pub use dc_box_config::DcBoxConfig;
pub use error::CoreError;
pub use model_registry::{ModelRegistry, ModelSpec};
pub use mrope::{
    build_mrope_position_ids, contiguous_mrope_axis_map, interleaved_mrope_axis_map,
    mrope_axis_map, MropeAxis, MropePositionIds, MropeSegment, VisionEmbedding,
    QWEN4_MROPE_SECTION,
};
pub use probe::{
    evaluate_f32_differential, next_range_f32, parse_meminfo_kb_field, percentile_stats,
    splitmix64, OpCorrectnessResult,
};
pub use roles::{
    AttnGateType, ExpertQuant, MemoryClass, MoeWeightFormat, QuantSpec, ScaleKind, TensorDType,
    WeightQuant,
};
pub use rope::{
    build_rope_cos_sin_f16, build_rope_cos_sin_f16_scaled, build_rope_cos_sin_f16_with_freqs,
    build_rope_cos_sin_f32, build_rope_cos_sin_f32_scaled, build_rope_cos_sin_f32_with_freqs,
    compute_rope_inv_freq_scaled, compute_rope_inv_freq_with_freqs, yarn_get_mscale, RopeFreqs,
    RopeLlama3Params, RopeYarnParams, MAX_ROPE_FREQ_LEN,
};
pub use util::{
    fnv1a_32, fnv1a_64, fnv1a_64_update, hex_decode, hex_decode_to_slice, hex_encode,
    hex_encode_to_slice, lexically_normalize, write_atomic, AtomicTempFile,
};
