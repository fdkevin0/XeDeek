//! Quarantined OS primitives for XeDeek (`xedeek-sys`):
//! - Zero-copy `ReadOnlyMmap`, unlinked `TempFileMmap`, `O_DIRECT` + `io_uring` block/PLE I/O,
//!   and NVMe APST keepalive
//! - Physical-first CCX/CCD-aware `SpinPool`, CPU topology detection, core pinning, and ViT core isolation
//! - XDG Base Directory resolution, VRAM calibration store, and hardware profile store

// Quarantined OS syscall, mmap, O_DIRECT/io_uring, and thread-affinity boundary.
#![allow(
    unsafe_code,
    reason = "Quarantined OS syscall, mmap, O_DIRECT/io_uring, and thread-affinity boundary"
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod calibration;
pub mod cpu_isa;
pub mod error;
pub mod hardware_profile;
pub mod mmap;
pub mod spin_pool;
pub mod sync_ptr;
pub mod xdg;

pub use calibration::{
    lookup_vram_calibration, CalibrationStore, VramCalibrationLookupResult,
    VramCalibrationLookupStatus, VramCalibrationRecord,
};
pub use cpu_isa::{CpuIsa, CpuIsaChoice};
pub use error::SysError;
pub use hardware_profile::{
    evaluate_op_health, BaselineHealth, CpuProfile, DispatchPolicy, EnvCheckStatus, EnvDiagnostic,
    GpuProfile, HardwareFingerprint, HardwareProfile, HardwareProfileStore, OpDiagnostic,
    OpHealthInput, OpHealthStatus, OpRegime, DEFAULT_OP_EFFICIENCY_THRESHOLD_PCT,
    HARDWARE_PROFILE_SCHEMA_VERSION, LATENCY_BOUND_EFFICIENCY_THRESHOLD_PCT,
    READ_WRITE_SYMMETRIC_BW_FACTOR,
};
pub use mmap::{
    align_direct_range, direct_ple_slot_bytes, fs_available_bytes, host_mem_available_bytes,
    host_mem_total_bytes, inference_active_count, is_prewarm_complete, new_io_activity_tracker,
    open_unlinked_temp_file, parse_meminfo_available_bytes, parse_meminfo_total_bytes,
    read_host_ram_bytes_from, ApstKeepaliveConfig, DirectBlockIo, DirectBlockRead,
    DirectBlockWrite, DirectPleReader, DirectReadReq, InferenceActiveGuard, NvmeApstKeepalive,
    ReadOnlyMmap, TempFileMmap, TempFileMmapWriter, APST_DEFAULT_INTERVAL_MS, DIRECT_BLOCK_ALIGN,
    DIRECT_BLOCK_DEFAULT_QD, DIRECT_PLE_BLOCK_BYTES, DIRECT_PLE_MAX_BATCH,
};
pub use spin_pool::{
    build_physical_first_cpu_order, detect_cpu_topology, pin_current_thread,
    plan_vit_core_isolation, read_cpu_sysfs, spin_pool_cpus, CpuTopology, SpinPool,
    VitCoreIsolationTier, VitCorePlan,
};
pub use sync_ptr::SyncMutPtr;
pub use xdg::{
    resolve_hf_hub_cache_dir, resolve_hf_hub_cache_dir_with, sanitize_model_id, XdgPaths,
    ENV_HF_HOME, ENV_HUGGINGFACE_HUB_CACHE, ENV_MODELS_DIR, KERNEL_PACK_FILENAME, XDG_APP_DIR,
};

#[cfg(test)]
pub(crate) fn eq_path(got: impl AsRef<std::path::Path>, want: &str) {
    assert_eq!(got.as_ref(), std::path::Path::new(want));
}

#[cfg(test)]
pub(crate) fn env_from<'a>(
    vars: &'a [(&'a str, &'a str)],
) -> impl FnMut(&str) -> Option<std::ffi::OsString> + 'a {
    move |key| {
        vars.iter()
            .find_map(|&(k, v)| (k == key).then(|| std::ffi::OsString::from(v)))
    }
}
