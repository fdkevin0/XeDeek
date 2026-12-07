//! Pure Safe Rust core types for XeDeek: model configurations, XDG registry,
//! layered preset resolution, VRAM calibration records, and A770 quantization layouts.
//!
//! This crate enforces `#![forbid(unsafe_code)]` and has zero GPU or SYCL dependencies.
//!
//! # Example
//!
//! ```
//! use xedeek_core::{ModelConfig, TensorDType};
//!
//! let cfg = ModelConfig::qwen3_14b();
//! cfg.validate()?;
//! assert_eq!(cfg.qkv_dim(), 7168);
//! assert_eq!(TensorDType::Nvfp4G16 as u32, 6);
//! # Ok::<(), xedeek_core::CoreError>(())
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(missing_docs)]

// --- v2 Daemon & XDG Configuration API ---
pub mod calibration;
pub mod daemon_config;
pub mod hardware_profile;
pub mod model_registry;
pub mod xdg;

// --- Core Model, Quantization & Utility Modules ---
pub mod config;
pub mod error;
pub mod preset;
pub mod presets_model;
pub mod quant;
pub mod roles;
pub mod rope;
pub mod util;

// v2 API re-exports
pub use calibration::{
    lookup_vram_calibration, CalibrationStore, VramCalibrationLookupResult,
    VramCalibrationLookupStatus, VramCalibrationRecord,
};
pub use daemon_config::{
    DaemonConfig, DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT, DEFAULT_DRAIN_TIMEOUT_SECS,
    DEFAULT_IDLE_TIMEOUT_SECS, DEFAULT_KEEP_ALIVE_SECS, DEFAULT_KV_CACHE_DISK_GB,
    DEFAULT_KV_CACHE_TTL_HOURS, DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_QUEUED_REQUESTS,
    DEFAULT_SESSION_LOG_MAX_MB,
};
pub use hardware_profile::{
    evaluate_op_health, BaselineHealth, CpuIsaChoice, CpuProfile, DispatchPolicy, EnvCheckStatus,
    EnvDiagnostic, GpuProfile, HardwareFingerprint, HardwareProfile, HardwareProfileStore,
    OpDiagnostic, OpHealthInput, OpHealthStatus, OpRegime, DEFAULT_OP_EFFICIENCY_THRESHOLD_PCT,
    HARDWARE_PROFILE_SCHEMA_VERSION, LATENCY_BOUND_EFFICIENCY_THRESHOLD_PCT,
    READ_WRITE_SYMMETRIC_BW_FACTOR,
};
pub use model_registry::{resolve_against_models_dir, ModelRegistry, ModelSpec};
pub use xdg::{sanitize_model_id, XdgPaths, ENV_MODELS_DIR, KERNEL_PACK_FILENAME, XDG_APP_DIR};

// Core re-exports
pub use config::{
    DFlash2Config, ModelConfig, ModelFamily, ModelFamilyCapabilities, EAGLE3_MAX_AUX_LAYERS,
    IMAGE_PAD_TOKEN_ID,
};
pub use error::CoreError;
pub use roles::{AttnGateType, ExpertQuant, TensorDType, WeightQuant};
pub use rope::{build_rope_cos_sin_f16, compute_rope_inv_freq, yarn_get_mscale, RopeYarnParams};
pub use util::{
    fnv1a_32, fnv1a_64, fnv1a_64_update, write_atomic, FNV1A_32_OFFSET_BASIS, FNV1A_32_PRIME,
    FNV1A_64_OFFSET_BASIS, FNV1A_64_PRIME,
};

pub use preset::{lexically_normalize, TargetModelKind};
