//! Pure Safe Rust core types for XeDeek: model configs, XDG registry, calibration, and quant layouts.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]

// --- v2 Daemon & XDG Configuration API ---
#[path = "env/calibration.rs"]
pub mod calibration;
pub mod daemon_config;
#[path = "env/hardware_profile.rs"]
pub mod hardware_profile;
pub mod model_registry;
#[path = "env/xdg.rs"]
pub mod xdg;

// --- Core Model, Quantization & Utility Modules ---
pub mod arch;
pub mod config;
pub mod error;
pub mod presets_model;
#[path = "env/probe.rs"]
pub mod probe;
pub mod quant;
pub mod roles;
pub mod rope;
pub mod util;

// v2 API re-exports
pub use calibration::{CalibrationStore, VramCalibrationLookupStatus, VramCalibrationRecord};
pub use daemon_config::DaemonConfig;
pub use hardware_profile::{
    evaluate_op_health, BaselineHealth, CpuIsaChoice, CpuProfile, DispatchPolicy, EnvCheckStatus,
    EnvDiagnostic, GpuProfile, HardwareFingerprint, HardwareProfile, HardwareProfileStore,
    OpDiagnostic, OpHealthInput, OpHealthStatus, OpRegime,
};
pub use model_registry::{ModelRegistry, ModelSpec};
pub use xdg::{XdgPaths, ENV_MODELS_DIR, KERNEL_PACK_FILENAME};

// Core re-exports
pub use config::{
    AttnBias, DFlash2Config, DraftSupport, ModelConfig, ModelFamily, ModelFamilyCapabilities,
    MoeConfig, MtpConfig, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
    ResidualConfig, TokenMixerConfig, EAGLE3_MAX_AUX_LAYERS, IMAGE_PAD_TOKEN_ID,
    NEMOCHONK_MAX_BLOCKS,
};
pub use error::CoreError;
pub use probe::{
    evaluate_f32_differential, next_range_f32, parse_meminfo_kb_field, percentile_stats,
    splitmix64, OpCorrectnessResult,
};
pub use roles::{AttnGateType, ExpertQuant, TensorDType, WeightQuant};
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

/// Compile-time XeDeek version (`XEDEEK_VERSION` override, falling back to `CARGO_PKG_VERSION`).
pub const XEDEEK_VERSION: &str = match option_env!("XEDEEK_VERSION") {
    Some(v) if !v.is_empty() => v,
    _ => env!("CARGO_PKG_VERSION"),
};

#[cfg(test)]
mod tests {
    use super::XEDEEK_VERSION;

    #[test]
    fn xedeek_version_matches_compile_time_env_or_pkg_version() {
        assert_ne!(XEDEEK_VERSION, "");
        assert_eq!(
            XEDEEK_VERSION,
            option_env!("XEDEEK_VERSION")
                .filter(|v| !v.is_empty())
                .unwrap_or(env!("CARGO_PKG_VERSION"))
        );
    }
}
