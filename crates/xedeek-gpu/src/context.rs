//! Safe RAII GPU context with `XeDirect` (zero-UMD `xe.ko`) and `LevelZero` backends, GPU
//! discovery, and Compute vs. BCS Copy ordinal selection.

use std::ffi::{c_void, CStr};
use std::fmt;
use std::ptr;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::arch_spec::{intel_gpu_arch, GpuArchSpec, DEFAULT_XE_CORES, INTEL_PCI_VENDOR_ID};
use crate::device_select::{
    enumerate_intel_drm_devices, find_xe_render_node_for, select_level_zero_index,
    GpuDeviceSelection,
};
use crate::discovery::{resolve_kernel_source_for_arch, KernelSource};
use crate::error::{ze_check, L0Error, L0Result};
use crate::fat_binary::inspect_trailer;
use crate::ffi::{
    ze_command_queue_group_properties_t, ze_context_desc_t, ze_context_handle_t,
    ze_device_handle_t, ze_device_memory_properties_t, ze_device_properties_t, ze_device_uuid_t,
    ze_driver_extension_properties_t, ze_driver_handle_t, ze_driver_properties_t, ze_result_t,
    PfnZeCommandListImmediateAppendCommandListsExp, ZeLib,
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY,
    ZE_DEVICE_TYPE_GPU, ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME, ZE_INIT_FLAG_GPU_ONLY,
    ZE_MAX_DEVICE_NAME, ZE_MAX_DEVICE_UUID_SIZE, ZE_MAX_EXTENSION_NAME, ZE_RESULT_SUCCESS,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, ZE_STRUCTURE_TYPE_CONTEXT_DESC,
    ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES, ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2,
    ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES,
};
use crate::xe_direct::backend::{sysfs_device_id, sysfs_max_freq_mhz, XeBackend};
use crate::xe_direct::{XeDevice, XeDeviceInfo};
use crate::zebin_pack::{resolve_pack_path_for_arch, PackPayloadKind, ZebinPack};

/// Human-readable GPU device properties queried from Level Zero.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Device name reported by Level Zero (e.g. `Intel(R) Arc(TM) Graphics`).
    pub name: String,
    /// PCI vendor ID (`0x8086` for Intel).
    pub vendor_id: u32,
    /// PCI device ID (e.g. `0x56a0` for DG2 ACM-G10).
    pub device_id: u32,
    /// Level Zero driver version reported by `zeDriverGetProperties` (used for JIT cache keying).
    pub driver_version: u32,
    /// Total device-local VRAM across memory banks in bytes (`zeDeviceGetMemoryProperties`).
    pub total_vram_bytes: u64,
    /// Maximum single allocation size in bytes.
    pub max_mem_alloc_size: u64,
    /// Total execution units (`num_slices * num_subslices_per_slice * num_eus_per_subslice`).
    pub total_eus: u32,
    /// Core clock rate in MHz.
    pub core_clock_mhz: u32,
    /// Device timer resolution (cycles/sec under Level Zero 1.2 `DEVICE_PROPERTIES_1_2`).
    pub timer_resolution: u64,
    /// Number of valid bits in hardware kernel timestamp counters.
    pub kernel_timestamp_valid_bits: u32,
}

impl DeviceInfo {
    /// Looks up the declarative [`GpuArchSpec`] for this device's PCI `(vendor_id, device_id)`.
    #[must_use]
    pub const fn arch_spec(&self) -> Option<&'static GpuArchSpec> {
        GpuArchSpec::from_pci_id(self.vendor_id, self.device_id)
    }

    /// Maps Intel PCI `(vendor_id, device_id)` to the expected `ocloc` / `.zebin_pack`
    /// AOT architecture tag (see [`intel_gpu_arch`]).
    #[must_use]
    pub const fn expected_device_arch(&self) -> Option<&'static str> {
        intel_gpu_arch(self.vendor_id, self.device_id)
    }

    /// Effective Xe-core count from [`GpuArchSpec`], falling back to `total_eus / 16` or default.
    #[must_use]
    pub const fn xe_cores(&self) -> u32 {
        match self.arch_spec() {
            Some(spec) => spec.xe_cores,
            None if self.total_eus >= 16 => self.total_eus / 16,
            None => DEFAULT_XE_CORES,
        }
    }
}

/// Environment variable selecting the GPU backend (`auto`, `xe`/`xe_direct`, `l0`/`level_zero`).
pub(crate) const GPU_BACKEND_ENV_VAR: &str = "XEDEEK_GPU_BACKEND";

/// Requested GPU backend for [`L0Context::new_with_backend`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GpuBackendSelection {
    /// Prefer zero-UMD `XeDirect` on supported `xe.ko` GPUs with AOT kernels, else Level Zero.
    #[default]
    Auto,
    /// Force zero-UMD direct `xe.ko` (never loads `libze_loader.so.1`).
    XeDirect,
    /// Force Level Zero (regression / bit-exact oracle).
    LevelZero,
}

impl FromStr for GpuBackendSelection {
    type Err = L0Error;

    fn from_str(raw: &str) -> L0Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "xe" | "xe_direct" => Ok(Self::XeDirect),
            "l0" | "level_zero" => Ok(Self::LevelZero),
            other => Err(L0Error::InvalidArgument(format!(
                "invalid {GPU_BACKEND_ENV_VAR}=`{other}` (expected auto, xe, xe_direct, l0, or level_zero)"
            ))),
        }
    }
}

impl GpuBackendSelection {
    /// Parse a backend selector (`auto`, `xe`/`xe_direct`, `l0`/`level_zero`, case-insensitive).
    pub fn parse(raw: &str) -> L0Result<Self> {
        raw.parse()
    }

    /// Parse `XEDEEK_GPU_BACKEND`, defaulting to [`Self::Auto`] when unset or empty.
    pub fn from_env() -> L0Result<Self> {
        std::env::var(GPU_BACKEND_ENV_VAR)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map_or(Ok(Self::Auto), |v| Self::parse(&v))
    }
}

/// Backend actually driving an [`L0Context`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveGpuBackend {
    /// Zero-UMD direct `xe.ko` DRM UAPI.
    XeDirect,
    /// Level Zero via `libze_loader.so.1`.
    LevelZero,
}

impl ActiveGpuBackend {
    /// Stable snake-case label for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XeDirect => "xe_direct",
            Self::LevelZero => "level_zero",
        }
    }
}

/// Returns `true` for AOT architectures whose packets the `XeDirect` backend encodes
/// (selectable with `XEDEEK_GPU_BACKEND=xe`).
#[must_use]
pub const fn xe_direct_supports_arch(arch: &str) -> bool {
    match GpuArchSpec::from_target_name(arch) {
        Some(spec) => spec.xe_direct_supported,
        None => false,
    }
}

/// Returns `true` for hardware-validated architectures that `Auto` routes to `XeDirect`.
///
/// Both DG2 (`acm-g10`) and Xe2 (`bmg-g21`) default to zero-UMD `XeDirect` when running on
/// `xe.ko` with matching AOT `.zebin_pack`, falling back cleanly to `LevelZero` on `i915.ko`,
/// unsupported GPUs, or `spir64` JIT fallback.
#[must_use]
pub const fn xe_direct_supports_arch_auto(arch: &str) -> bool {
    xe_direct_supports_arch(arch)
}

/// Returns `true` if `source` resolves to native AOT `.zebin` kernels for `arch` (not SPIR-V only).
#[must_use]
pub fn aot_kernel_source_available(source: &KernelSource, arch: &str) -> bool {
    let embedded_aot = |path: &std::path::Path| {
        inspect_trailer(path).ok().flatten().is_some_and(|t| {
            t.entries
                .iter()
                .any(|e| e.slice_kind == PackPayloadKind::AotZebin && e.device_arch == arch)
        })
    };
    let pack_aot = |path: &std::path::Path| {
        resolve_pack_path_for_arch(path, Some(arch))
            .and_then(|p| ZebinPack::inspect_file(p).ok())
            .is_some_and(|h| h.payload_kind == PackPayloadKind::AotZebin && h.device_arch == arch)
    };
    match source {
        KernelSource::EmbeddedSelf(exe) => embedded_aot(exe),
        KernelSource::EnvOverride(path) | KernelSource::DevFallback(path) => {
            embedded_aot(path) || pack_aot(path)
        }
    }
}

/// Minimum VRAM reserve subtracted from raw `DRM_XE_QUERY_MEM_REGIONS` totals (`384 MiB`)
/// so `Direct-xe` matches Level Zero's conservative usable ceiling plus `InstructionHeap` /
/// WC batch-ring overhead and avoids Xe TTM VRAM-to-GTT eviction thrashing.
const XE_DIRECT_MIN_VRAM_RESERVE_BYTES: u64 = 384 * 1024 * 1024;

const fn xe_usable_vram_bytes(raw: u64) -> u64 {
    if raw <= 512 * 1024 * 1024 {
        return raw;
    }
    let pct975 = ((raw as u128 * 975) / 1000) as u64;
    let sub384 = raw.saturating_sub(XE_DIRECT_MIN_VRAM_RESERVE_BYTES);
    if pct975 < sub384 {
        pct975
    } else {
        sub384
    }
}

/// Map `DEVICE_QUERY` results to the backend-neutral [`DeviceInfo`].
fn device_info_from_xe(info: &XeDeviceInfo, core_clock_mhz: u32) -> DeviceInfo {
    let total_vram_bytes = xe_usable_vram_bytes(info.total_vram_bytes());
    let name = match GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, u32::from(info.device_id)) {
        Some(spec) => format!("{} (xe.ko)", spec.display_name),
        None => format!("Intel(R) Xe GPU 0x{:04x} (xe.ko)", info.device_id),
    };
    DeviceInfo {
        name,
        vendor_id: INTEL_PCI_VENDOR_ID,
        device_id: u32::from(info.device_id),
        driver_version: 0,
        total_vram_bytes,
        max_mem_alloc_size: total_vram_bytes,
        total_eus: info.total_eus,
        core_clock_mhz,
        timer_resolution: info.main_gt().map_or(0, |gt| u64::from(gt.reference_clock)),
        kernel_timestamp_valid_bits: 36,
    }
}

/// Map `xe.ko` engines to queue ordinals (`0` = CCS, `1` = BCS when present).
fn queue_ordinals_from_xe(info: &XeDeviceInfo) -> QueueOrdinals {
    let compute_num_queues = info.compute_engines().len() as u32;
    let copy_num_queues = info.copy_engines().len() as u32;
    let has_dedicated_bcs = copy_num_queues > 0;
    QueueOrdinals {
        compute: 0,
        compute_num_queues,
        copy: u32::from(has_dedicated_bcs),
        copy_num_queues: if has_dedicated_bcs {
            copy_num_queues
        } else {
            compute_num_queues
        },
        has_dedicated_bcs,
    }
}

/// Advertised Level Zero driver extension name and packed `(major << 16 | minor)` version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverExtension {
    /// Extension identifier reported by `zeDriverGetExtensionProperties`.
    pub name: String,
    /// Packed Level Zero extension version (`ZE_MAKE_VERSION(major, minor)`).
    pub version: u32,
}

impl DriverExtension {
    /// Major extension version component (`version >> 16`).
    #[inline]
    #[must_use]
    pub const fn major(&self) -> u32 {
        self.version >> 16
    }

    /// Minor extension version component (`version & 0xffff`).
    #[inline]
    #[must_use]
    pub const fn minor(&self) -> u32 {
        self.version & 0xffff
    }
}

/// Probed Level Zero command-list graph / replay driver capabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DriverGraphCaps {
    /// Version of `ZE_experimental_immediate_command_list_append` if advertised by the driver.
    pub immediate_append_exp_version: Option<u32>,
    /// Version of `ZE_experimental_mutable_command_list` if advertised by the driver.
    pub mutable_command_list_exp_version: Option<u32>,
    /// Version of `ZE_extension_mutable_command_list` if advertised by the driver.
    pub mutable_command_list_ext_version: Option<u32>,
    /// `true` when `zeCommandListImmediateAppendCommandListsExp` resolved to a non-null pointer.
    pub has_immediate_append_exp_fn: bool,
    /// `true` when both `zeCommandListGetNextCommandIdExp` and `zeCommandListUpdateMutableCommandsExp` resolved.
    pub has_mutable_cmdlist_exp_fns: bool,
}

impl DriverGraphCaps {
    /// Returns `true` if `zeCommandListImmediateAppendCommandListsExp` is usable on this driver.
    #[inline]
    #[must_use]
    pub const fn supports_immediate_append_exp(&self) -> bool {
        self.immediate_append_exp_version.is_some() && self.has_immediate_append_exp_fn
    }

    /// Returns `true` if `ZE_experimental_mutable_command_list` functions are usable on this driver.
    #[inline]
    #[must_use]
    pub const fn supports_mutable_command_list_exp(&self) -> bool {
        self.mutable_command_list_exp_version.is_some() && self.has_mutable_cmdlist_exp_fns
    }
}

/// Discovered hardware command queue group ordinals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueOrdinals {
    /// Compute engine group ordinal (supports kernels + copy).
    pub compute: u32,
    /// Number of physical queues in the compute group.
    pub compute_num_queues: u32,
    /// Dedicated Blitter/Copy-Engine (BCS) ordinal if present, otherwise falls back to `compute`.
    pub copy: u32,
    /// Number of physical queues in the copy group.
    pub copy_num_queues: u32,
    /// `true` when `copy` is a dedicated copy-only hardware engine (BCS).
    pub has_dedicated_bcs: bool,
}

#[derive(Default)]
pub(crate) struct ListSync {
    submitted: AtomicU64,
    completed: AtomicU64,
    last_submit_epoch: AtomicU64,
}

impl ListSync {
    pub(crate) fn record_submit(&self, epoch: u64) -> u64 {
        self.last_submit_epoch.fetch_max(epoch, Ordering::AcqRel);
        self.submitted.fetch_add(1, Ordering::AcqRel) + 1
    }
    pub(crate) fn mark_completed_up_to(&self, seq: u64) {
        self.completed.fetch_max(seq, Ordering::AcqRel);
    }
    pub(crate) fn mark_all_completed(&self) {
        self.mark_completed_up_to(self.submitted.load(Ordering::Acquire));
    }
    pub(crate) fn has_in_flight_since(&self, since_epoch: u64) -> bool {
        self.submitted.load(Ordering::Acquire) > self.completed.load(Ordering::Acquire)
            && self.last_submit_epoch.load(Ordering::Acquire) > since_epoch
    }
}

#[derive(Default)]
pub(crate) struct SyncTracker {
    pub(crate) submit_epoch: AtomicU64,
    pub(crate) unsynced_buffer_drops: AtomicU64,
    lists: Mutex<Vec<Weak<ListSync>>>,
}

impl SyncTracker {
    pub(crate) fn register_list(&self) -> Arc<ListSync> {
        let list = Arc::new(ListSync::default());
        let mut g = self.lists.lock().unwrap_or_else(PoisonError::into_inner);
        g.retain(|w| w.strong_count() > 0);
        g.push(Arc::downgrade(&list));
        list
    }
    pub(crate) fn next_submit_epoch(&self) -> u64 {
        self.submit_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }
    pub(crate) fn has_in_flight_since(&self, since_epoch: u64) -> bool {
        self.lists
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
            .any(|l| l.has_in_flight_since(since_epoch))
    }
}

/// Level Zero loader, driver, device, and context handles.
pub(crate) struct ZeContext {
    pub(crate) lib: ZeLib,
    pub(crate) driver: ze_driver_handle_t,
    pub(crate) device: ze_device_handle_t,
    pub(crate) context: ze_context_handle_t,
}

// SAFETY: Level Zero context/driver/device handles are opaque driver objects safe to send across threads.
unsafe impl Send for ZeContext {}
// SAFETY: Level Zero context/device handles are thread-safe to share; mutable queues are synchronized at the Rust type level.
unsafe impl Sync for ZeContext {}

impl Drop for ZeContext {
    fn drop(&mut self) {
        if !self.context.is_null() {
            // SAFETY: `self.context` is owned by `ZeContext` and destroyed once when
            // all child buffers, modules, command lists, and event pools have been dropped.
            unsafe {
                let _ = (self.lib.ze_context_destroy)(self.context);
            }
        }
    }
}

pub(crate) enum GpuBackend {
    LevelZero(Box<ZeContext>),
    XeDirect(XeBackend),
}

pub(crate) struct ContextInner {
    pub(crate) backend: GpuBackend,
    fallback_reason: Option<&'static str>,
    pub(crate) info: DeviceInfo,
    pub(crate) ordinals: QueueOrdinals,
    pub(crate) sync: SyncTracker,
    pub(crate) flushed_h2d_bytes: AtomicU64,
    pub(crate) flushed_d2h_bytes: AtomicU64,
    pub(crate) flushed_d2d_bytes: AtomicU64,
    pub(crate) flushed_kernel_launches: AtomicU64,
    pub(crate) event_waits: AtomicU64,
    pub(crate) spin_wait_hits: AtomicU64,
    pub(crate) event_futex_fallbacks: AtomicU64,
}

/// Shared, reference-counted GPU context (`XeDirect` or `LevelZero` backend).
///
/// Cloning `L0Context` is cheap (`Arc` bump) and guarantees the underlying backend
/// context outlives every buffer, module, command list, and event pool created from it.
#[derive(Clone)]
pub struct L0Context {
    pub(crate) inner: Arc<ContextInner>,
}

impl fmt::Debug for L0Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("L0Context")
            .field("backend", &self.active_backend())
            .field("device", &self.inner.info)
            .field("ordinals", &self.inner.ordinals)
            .finish_non_exhaustive()
    }
}

fn ze_query_vec<T: Clone>(
    api: &'static str,
    init: T,
    mut f: impl FnMut(*mut u32, *mut T) -> ze_result_t,
) -> L0Result<Vec<T>> {
    let mut count: u32 = 0;
    ze_check(api, f(&raw mut count, ptr::null_mut()))?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut items = vec![init; count as usize];
    ze_check(api, f(&raw mut count, items.as_mut_ptr()))?;
    items.truncate(count as usize);
    Ok(items)
}

impl L0Context {
    /// Open the selected GPU with the backend from `XEDEEK_GPU_BACKEND` (default `Auto`) and
    /// device from `--device` / `XEDEEK_GPU_DEVICE` (default `Auto`, preferring discrete Arc GPUs).
    pub fn new() -> L0Result<Self> {
        Self::new_with_selection(
            GpuBackendSelection::from_env()?,
            &GpuDeviceSelection::effective()?,
        )
    }

    /// Open the effective GPU device with an explicit backend selection.
    pub fn new_with_backend(selection: GpuBackendSelection) -> L0Result<Self> {
        Self::new_with_selection(selection, &GpuDeviceSelection::effective()?)
    }

    /// Open a GPU with explicit backend and device selections.
    ///
    /// `Auto` backend uses `XeDirect` (zero `dlopen` of `libze_loader.so.1`) when the selected
    /// `xe.ko` render node exposes a supported arch with AOT kernels available, and otherwise
    /// falls back to Level Zero for that same device selection, recording
    /// [`Self::backend_fallback_reason`]. `XeDirect` never falls back, and explicit invalid
    /// device selections (`Index`/`RenderNode`) fail immediately instead of falling back to GPU 0.
    pub fn new_with_selection(
        selection: GpuBackendSelection,
        device_selection: &GpuDeviceSelection,
    ) -> L0Result<Self> {
        match selection {
            GpuBackendSelection::LevelZero => {
                Self::from_lib(ZeLib::load_default()?, device_selection, None)
            }
            GpuBackendSelection::XeDirect => {
                Self::open_xe_direct(false, device_selection).map_err(|(reason, err)| {
                    L0Error::InvalidArgument(format!(
                        "{GPU_BACKEND_ENV_VAR}=xe_direct unavailable ({reason}): {err}"
                    ))
                })
            }
            GpuBackendSelection::Auto => match Self::open_xe_direct(true, device_selection) {
                Ok(ctx) => Ok(ctx),
                Err(("invalid_device", err)) => Err(err),
                Err((reason, _)) => {
                    Self::from_lib(ZeLib::load_default()?, device_selection, Some(reason))
                }
            },
        }
    }

    /// `auto` additionally requires a hardware-validated arch and AOT kernels.
    fn open_xe_direct(
        auto: bool,
        device_selection: &GpuDeviceSelection,
    ) -> Result<Self, (&'static str, L0Error)> {
        let node = find_xe_render_node_for(device_selection)?;
        if let Some(dev_id) = sysfs_device_id(&node) {
            Self::validate_xe_direct_arch(dev_id, auto)?;
        }
        let device =
            XeDevice::open_with_device_vram_budget(&node).map_err(|e| ("xe_open_failed", e))?;
        let info = device_info_from_xe(device.info(), sysfs_max_freq_mhz(&node));
        Self::validate_xe_direct_arch(info.device_id, auto)?;
        Self::from_xe_device(device, info).map_err(|e| ("xe_open_failed", e))
    }

    fn validate_xe_direct_arch(
        device_id: u32,
        auto: bool,
    ) -> Result<&'static str, (&'static str, L0Error)> {
        let detected = intel_gpu_arch(0x8086, device_id);
        let arch = detected
            .filter(|&a| xe_direct_supports_arch(a))
            .ok_or_else(|| {
                (
                    "unsupported_arch",
                    L0Error::InvalidArgument(format!(
                        "device 0x{device_id:04x} arch {detected:?} is not supported by xe_direct"
                    )),
                )
            })?;
        if auto && !xe_direct_supports_arch_auto(arch) {
            return Err((
                "experimental_arch",
                L0Error::InvalidArgument(format!(
                    "{arch} experimental; opt in with {GPU_BACKEND_ENV_VAR}=xe"
                )),
            ));
        }
        if auto && !aot_kernel_source_available(&resolve_kernel_source_for_arch(Some(arch)), arch) {
            return Err((
                "spirv_only",
                L0Error::Zebin(format!("no AOT .zebin kernels available for {arch}")),
            ));
        }
        Ok(arch)
    }

    fn from_xe_device(device: XeDevice, info: DeviceInfo) -> L0Result<Self> {
        let ordinals = queue_ordinals_from_xe(device.info());
        let backend = XeBackend::new(device)?;
        Ok(Self::from_parts(
            GpuBackend::XeDirect(backend),
            None,
            info,
            ordinals,
        ))
    }

    fn from_parts(
        backend: GpuBackend,
        fallback_reason: Option<&'static str>,
        info: DeviceInfo,
        ordinals: QueueOrdinals,
    ) -> Self {
        Self {
            inner: Arc::new(ContextInner {
                backend,
                fallback_reason,
                info,
                ordinals,
                sync: SyncTracker::default(),
                flushed_h2d_bytes: AtomicU64::new(0),
                flushed_d2h_bytes: AtomicU64::new(0),
                flushed_d2d_bytes: AtomicU64::new(0),
                flushed_kernel_launches: AtomicU64::new(0),
                event_waits: AtomicU64::new(0),
                spin_wait_hits: AtomicU64::new(0),
                event_futex_fallbacks: AtomicU64::new(0),
            }),
        }
    }

    /// Backend driving this context.
    #[must_use]
    pub fn active_backend(&self) -> ActiveGpuBackend {
        match self.inner.backend {
            GpuBackend::LevelZero(_) => ActiveGpuBackend::LevelZero,
            GpuBackend::XeDirect(_) => ActiveGpuBackend::XeDirect,
        }
    }

    /// Why `Auto` selection fell back to Level Zero (e.g. `"i915"`, `"unsupported_arch"`,
    /// `"experimental_arch"`, `"spirv_only"`, `"xe_open_failed"`), or `None`.
    #[must_use]
    pub fn backend_fallback_reason(&self) -> Option<&str> {
        self.inner.fallback_reason
    }

    /// Level Zero handles, or an error under the `XeDirect` backend.
    pub(crate) fn ze(&self) -> L0Result<&ZeContext> {
        match &self.inner.backend {
            GpuBackend::LevelZero(ze) => Ok(ze),
            GpuBackend::XeDirect(_) => Err(L0Error::InvalidArgument(
                "operation requires the Level Zero backend".into(),
            )),
        }
    }

    /// Direct `xe.ko` backend, or `None` under Level Zero.
    pub(crate) fn xe(&self) -> Option<&XeBackend> {
        match &self.inner.backend {
            GpuBackend::XeDirect(xe) => Some(xe),
            GpuBackend::LevelZero(_) => None,
        }
    }

    fn from_lib(
        lib: ZeLib,
        device_selection: &GpuDeviceSelection,
        fallback_reason: Option<&'static str>,
    ) -> L0Result<Self> {
        // SAFETY: `zeInit` initializes the Level Zero loader/drivers for GPU devices.
        ze_check("zeInit", unsafe { (lib.ze_init)(ZE_INIT_FLAG_GPU_ONLY) })?;

        let drivers = ze_query_vec("zeDriverGet", ptr::null_mut(), |c, p| {
            // SAFETY: Querying driver count (null `p`) or filling `p` with capacity `*c`.
            unsafe { (lib.ze_driver_get)(c, p) }
        })?;
        let mut gpu_devices = Vec::new();
        for driver in drivers {
            let driver_version = query_driver_version(&lib, driver)?;
            let devs = ze_query_vec("zeDeviceGet", ptr::null_mut(), |c, p| {
                // SAFETY: `driver` is valid; querying count (null `p`) or filling `p` with capacity `*c`.
                unsafe { (lib.ze_device_get)(driver, c, p) }
            })?;
            for dev in devs {
                let props = query_device_properties(&lib, dev)?;
                if props.device_type == ZE_DEVICE_TYPE_GPU {
                    let vram =
                        query_total_vram_bytes(&lib, dev).unwrap_or(props.max_mem_alloc_size);
                    gpu_devices.push((
                        driver,
                        dev,
                        parse_device_info(&props, vram, driver_version),
                    ));
                }
            }
        }

        let device_keys: Vec<(u32, u32, u64)> = gpu_devices
            .iter()
            .map(|(_, _, info)| (info.vendor_id, info.device_id, info.total_vram_bytes))
            .collect();
        let drm_candidates = enumerate_intel_drm_devices();
        let chosen_idx = select_level_zero_index(&device_keys, device_selection, &drm_candidates)?;
        let (driver, device, info) = gpu_devices.swap_remove(chosen_idx);
        let ordinals = discover_queue_ordinals(&lib, device)?;
        let desc = ze_context_desc_t {
            stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut context: ze_context_handle_t = ptr::null_mut();
        // SAFETY: `driver` is a valid driver handle and `desc`/`context` pointers are valid.
        let rc = unsafe { (lib.ze_context_create)(driver, &raw const desc, &raw mut context) };
        ze_check("zeContextCreate", rc)?;
        let ze = ZeContext {
            lib,
            driver,
            device,
            context,
        };
        Ok(Self::from_parts(
            GpuBackend::LevelZero(Box::new(ze)),
            fallback_reason,
            info,
            ordinals,
        ))
    }

    /// Return static properties of the selected GPU device.
    pub fn device_info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// Return discovered Compute and BCS Copy queue group ordinals.
    pub(crate) fn queue_ordinals(&self) -> QueueOrdinals {
        self.inner.ordinals
    }

    /// Monotonic context-wide GPU command submission epoch.
    pub(crate) fn submit_epoch(&self) -> u64 {
        self.inner.sync.submit_epoch.load(Ordering::Acquire)
    }
    /// Returns `true` if any live [`ImmediateList`](crate::ImmediateList) has unsynchronized GPU work.
    pub fn has_in_flight_work(&self) -> bool {
        self.inner.sync.has_in_flight_since(0)
    }
    /// Returns `true` if any live command list has unsynchronized GPU work submitted after `since_epoch`.
    pub(crate) fn has_in_flight_work_since(&self, since_epoch: u64) -> bool {
        self.inner.sync.has_in_flight_since(since_epoch)
    }
    /// Cumulative buffer drops while unsynchronized GPU work submitted after allocation was in flight.
    pub fn unsynced_buffer_drops(&self) -> u64 {
        self.inner
            .sync
            .unsynced_buffer_drops
            .load(Ordering::Relaxed)
    }

    /// Enumerate all Level Zero extensions advertised by the active GPU driver (empty under `XeDirect`).
    pub fn driver_extensions(&self) -> L0Result<Vec<DriverExtension>> {
        let Ok(ze) = self.ze() else {
            return Ok(Vec::new());
        };
        let init = ze_driver_extension_properties_t {
            name: [0; ZE_MAX_EXTENSION_NAME],
            version: 0,
        };
        let raw = ze_query_vec("zeDriverGetExtensionProperties", init, |c, p| {
            // SAFETY: `ze.driver` is valid; querying count (null `p`) or filling `p` with capacity `*c`.
            unsafe { (ze.lib.ze_driver_get_extension_properties)(ze.driver, c, p) }
        })?;
        Ok(raw
            .into_iter()
            .map(|ext| {
                let raw_bytes: [u8; ZE_MAX_EXTENSION_NAME] = ext.name.map(|c| c as u8);
                let name = CStr::from_bytes_until_nul(&raw_bytes).map_or_else(
                    |_| String::from_utf8_lossy(&raw_bytes).into_owned(),
                    |s| s.to_string_lossy().into_owned(),
                );
                DriverExtension {
                    name,
                    version: ext.version,
                }
            })
            .collect())
    }

    /// Resolve a typed Level Zero extension function pointer by exact C symbol name.
    ///
    /// Checks `libze_loader` exports first (preserving loader handle translation), then falls
    /// back to `zeDriverGetExtensionFunctionAddress`. Returns `None` if unavailable.
    ///
    /// # Safety
    /// Caller must ensure `F` is the exact C ABI `unsafe extern "C" fn(...)` type for `name`.
    pub(crate) unsafe fn resolve_extension_fn<F: Copy>(&self, name: &CStr) -> Option<F> {
        let ze = self.ze().ok()?;
        // SAFETY: Caller guarantees `F` matches the exported C ABI signature for `name`.
        let loader_fn = unsafe { ze.lib.try_load_sym::<F>(name.to_bytes_with_nul()) };
        if let Some(loader_fn) = loader_fn {
            return Some(loader_fn);
        }
        let mut addr: *mut c_void = ptr::null_mut();
        // SAFETY: `ze.driver` is a valid driver handle and `name` is NUL-terminated.
        let rc = unsafe {
            (ze.lib.ze_driver_get_extension_function_address)(
                ze.driver,
                name.as_ptr(),
                &raw mut addr,
            )
        };
        if rc == ZE_RESULT_SUCCESS && !addr.is_null() {
            // SAFETY: `zeDriverGetExtensionFunctionAddress` returned a non-null C function pointer
            // and caller guarantees `F` matches its exact `ze_api.h` ABI.
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&addr) })
        } else {
            None
        }
    }

    /// Probe driver support for command-list graph replay and mutable command lists.
    ///
    /// `XeDirect` always supports both (backed by second-level `XePrebakedBatch` replay).
    pub fn graph_capabilities(&self) -> L0Result<DriverGraphCaps> {
        if self.xe().is_some() {
            return Ok(DriverGraphCaps {
                immediate_append_exp_version: Some(1 << 16),
                mutable_command_list_exp_version: Some(1 << 16),
                mutable_command_list_ext_version: None,
                has_immediate_append_exp_fn: true,
                has_mutable_cmdlist_exp_fns: true,
            });
        }
        let exts = self.driver_extensions()?;
        let find_ver = |target: &str| {
            exts.iter()
                .find(|ext| ext.name == target)
                .map(|ext| ext.version)
        };
        let immediate_append_exp_version = find_ver(ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME);
        // SAFETY: `PfnZeCommandListImmediateAppendCommandListsExp` matches the exact `ze_api.h` C ABI.
        let has_immediate_append_exp_fn = unsafe {
            self.resolve_extension_fn::<PfnZeCommandListImmediateAppendCommandListsExp>(
                c"zeCommandListImmediateAppendCommandListsExp",
            )
        }
        .is_some();
        // Level Zero `MutableCmdListExp` was removed (negative ROI vs Direct-xe prebaked/ring);
        // mutable graphs remain supported exclusively on the `XeDirect` backend.
        Ok(DriverGraphCaps {
            immediate_append_exp_version,
            mutable_command_list_exp_version: None,
            mutable_command_list_ext_version: None,
            has_immediate_append_exp_fn,
            has_mutable_cmdlist_exp_fns: false,
        })
    }
}

fn query_driver_version(lib: &ZeLib, driver: ze_driver_handle_t) -> L0Result<u32> {
    let mut props = ze_driver_properties_t {
        stype: ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES,
        p_next: ptr::null_mut(),
        uuid: ze_device_uuid_t {
            id: [0; ZE_MAX_DEVICE_UUID_SIZE],
        },
        driver_version: 0,
    };
    // SAFETY: `driver` is a valid driver handle and `props` is initialized with `stype`.
    let rc = unsafe { (lib.ze_driver_get_properties)(driver, &raw mut props) };
    ze_check("zeDriverGetProperties", rc)?;
    Ok(props.driver_version)
}

fn query_device_properties(
    lib: &ZeLib,
    device: ze_device_handle_t,
) -> L0Result<ze_device_properties_t> {
    let mut props = ze_device_properties_t {
        stype: ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2,
        p_next: ptr::null_mut(),
        device_type: 0,
        vendor_id: 0,
        device_id: 0,
        flags: 0,
        subdevice_id: 0,
        core_clock_rate: 0,
        max_mem_alloc_size: 0,
        max_hardware_contexts: 0,
        max_command_queue_priority: 0,
        num_threads_per_eu: 0,
        physical_eu_simd_width: 0,
        num_eus_per_subslice: 0,
        num_subslices_per_slice: 0,
        num_slices: 0,
        timer_resolution: 0,
        timestamp_valid_bits: 0,
        kernel_timestamp_valid_bits: 0,
        uuid: ze_device_uuid_t {
            id: [0; ZE_MAX_DEVICE_UUID_SIZE],
        },
        name: [0; ZE_MAX_DEVICE_NAME],
    };
    // SAFETY: `device` is a valid device handle and `props` is initialized with `stype`.
    let rc = unsafe { (lib.ze_device_get_properties)(device, &raw mut props) };
    ze_check("zeDeviceGetProperties", rc)?;
    Ok(props)
}

fn query_total_vram_bytes(lib: &ZeLib, device: ze_device_handle_t) -> L0Result<u64> {
    let init = ze_device_memory_properties_t {
        stype: ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES,
        p_next: ptr::null_mut(),
        flags: 0,
        max_clock_rate: 0,
        max_bus_width: 0,
        total_size: 0,
        name: [0; ZE_MAX_DEVICE_NAME],
    };
    let mems = ze_query_vec("zeDeviceGetMemoryProperties", init, |c, p| {
        // SAFETY: `device` is valid; querying memory bank count (null `p`) or filling `p` with capacity `*c`.
        unsafe { (lib.ze_device_get_memory_properties)(device, c, p) }
    })?;
    Ok(mems
        .iter()
        .fold(0u64, |acc, m| acc.saturating_add(m.total_size)))
}

fn parse_device_info(
    props: &ze_device_properties_t,
    total_vram_bytes: u64,
    driver_version: u32,
) -> DeviceInfo {
    let raw_bytes: [u8; ZE_MAX_DEVICE_NAME] = props.name.map(|c| c as u8);
    let name = CStr::from_bytes_until_nul(&raw_bytes).map_or_else(
        |_| String::from_utf8_lossy(&raw_bytes).into_owned(),
        |s| s.to_string_lossy().into_owned(),
    );
    let total_eus = props
        .num_slices
        .saturating_mul(props.num_subslices_per_slice)
        .saturating_mul(props.num_eus_per_subslice);
    DeviceInfo {
        name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver_version,
        total_vram_bytes: if total_vram_bytes > 0 {
            total_vram_bytes
        } else {
            props.max_mem_alloc_size
        },
        max_mem_alloc_size: props.max_mem_alloc_size,
        total_eus,
        core_clock_mhz: props.core_clock_rate,
        timer_resolution: props.timer_resolution,
        kernel_timestamp_valid_bits: props.kernel_timestamp_valid_bits,
    }
}

/// Select Compute and dedicated BCS Copy ordinals from Level Zero queue group properties.
pub(crate) fn select_ordinals(groups: &[(u32, u32)]) -> L0Result<QueueOrdinals> {
    let (mut compute, mut dedicated_copy) = (None, None);
    for (ordinal, &(flags, num_queues)) in groups.iter().enumerate() {
        let ord = ordinal as u32;
        let is_compute = (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0;
        let is_copy = (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0;
        if is_compute {
            compute.get_or_insert((ord, num_queues));
        }
        if is_copy && !is_compute {
            dedicated_copy.get_or_insert((ord, num_queues));
        }
    }
    let (compute, compute_num_queues) = compute.ok_or(L0Error::NoComputeQueueGroup)?;
    let (copy, copy_num_queues, has_dedicated_bcs) = match dedicated_copy {
        Some((ord, n)) => (ord, n, true),
        None => (compute, compute_num_queues, false),
    };
    Ok(QueueOrdinals {
        compute,
        compute_num_queues,
        copy,
        copy_num_queues,
        has_dedicated_bcs,
    })
}

fn discover_queue_ordinals(lib: &ZeLib, device: ze_device_handle_t) -> L0Result<QueueOrdinals> {
    let init = ze_command_queue_group_properties_t {
        stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
        p_next: ptr::null_mut(),
        flags: 0,
        max_memory_fill_pattern_size: 0,
        num_queues: 0,
    };
    let props = ze_query_vec("zeDeviceGetCommandQueueGroupProperties", init, |c, p| {
        // SAFETY: `device` is valid; querying queue group count (null `p`) or filling `p` with capacity `*c`.
        unsafe { (lib.ze_device_get_command_queue_group_properties)(device, c, p) }
    })?;
    if props.is_empty() {
        return Err(L0Error::NoComputeQueueGroup);
    }
    let summary: Vec<(u32, u32)> = props.iter().map(|p| (p.flags, p.num_queues)).collect();
    select_ordinals(&summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_compute_and_dedicated_bcs_copy_ordinals() {
        let groups = [
            (
                ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE
                    | ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY,
                1,
            ),
            (ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, 2),
        ];
        let ord = select_ordinals(&groups).expect("ordinals");
        assert_eq!(ord.compute, 0);
        assert_eq!(ord.copy, 1);
        assert_eq!(ord.copy_num_queues, 2);
        assert!(ord.has_dedicated_bcs);
    }

    #[test]
    fn falls_back_to_compute_ordinal_when_no_dedicated_bcs() {
        let groups = [(
            ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE
                | ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY,
            1,
        )];
        let ord = select_ordinals(&groups).expect("ordinals");
        assert_eq!(ord.compute, 0);
        assert_eq!(ord.copy, 0);
        assert!(!ord.has_dedicated_bcs);
    }

    #[test]
    fn expected_device_arch_maps_intel_arc_pci_ids() {
        let mut info = DeviceInfo {
            name: String::new(),
            vendor_id: 0x8086,
            device_id: 0x56A0,
            driver_version: 0x0103_9f1e,
            total_vram_bytes: 16 * 1024 * 1024 * 1024,
            max_mem_alloc_size: 16 * 1024 * 1024 * 1024,
            total_eus: 512,
            core_clock_mhz: 2400,
            timer_resolution: 0,
            kernel_timestamp_valid_bits: 0,
        };
        assert_eq!(info.expected_device_arch(), Some("acm-g10"));
        info.device_id = 0x56A5;
        assert_eq!(info.expected_device_arch(), Some("acm-g11"));
        info.device_id = 0x56BA;
        assert_eq!(info.expected_device_arch(), Some("acm-g12"));
        info.device_id = 0xE20B;
        assert_eq!(info.expected_device_arch(), Some("bmg-g21"));
        info.device_id = 0x1234;
        assert_eq!(info.expected_device_arch(), None);
        info.vendor_id = 0x10DE;
        info.device_id = 0x56A0;
        assert_eq!(info.expected_device_arch(), None);
    }

    #[test]
    fn sync_tracker_tracks_multi_list_epochs_and_in_order_event_completion() {
        let tracker = SyncTracker::default();
        let l1 = tracker.register_list();
        let l2 = tracker.register_list();
        assert!(!tracker.has_in_flight_since(0));

        let e1 = tracker.next_submit_epoch();
        let s1 = l1.record_submit(e1);
        let e2 = tracker.next_submit_epoch();
        let s2 = l1.record_submit(e2);
        assert_eq!((e1, s1, e2, s2), (1, 1, 2, 2));
        assert!(tracker.has_in_flight_since(0));

        // Buffer allocated after l1's submits must not see l1's earlier work as unsynced.
        let alloc_epoch = tracker.submit_epoch.load(Ordering::Acquire);
        assert_eq!(alloc_epoch, 2);
        assert!(!tracker.has_in_flight_since(alloc_epoch));

        // Subsequent submit on independent l2 marks work in-flight after alloc_epoch.
        let e3 = tracker.next_submit_epoch();
        let s3 = l2.record_submit(e3);
        assert!(tracker.has_in_flight_since(alloc_epoch));

        // Partial in-order completion on l1 leaves s2 in-flight on l1 and s3 on l2.
        l1.mark_completed_up_to(s1);
        assert!(l1.has_in_flight_since(0));
        assert!(tracker.has_in_flight_since(alloc_epoch));

        // Completing l2 clears work after alloc_epoch even while l1 still has s2 in-flight.
        l2.mark_completed_up_to(s3);
        assert!(!l2.has_in_flight_since(0));
        assert!(!tracker.has_in_flight_since(alloc_epoch));
        assert!(tracker.has_in_flight_since(0));

        // Full completion on l1 clears all in-flight state.
        l1.mark_all_completed();
        assert!(!tracker.has_in_flight_since(0));

        // Unsynced drop counter increments atomically and dead Weak list entries are pruned.
        tracker
            .unsynced_buffer_drops
            .fetch_add(1, Ordering::Relaxed);
        assert_eq!(tracker.unsynced_buffer_drops.load(Ordering::Relaxed), 1);
        drop(l1);
        let l3 = tracker.register_list();
        assert!(!l3.has_in_flight_since(0));
        assert!(!tracker.has_in_flight_since(0));
    }

    #[test]
    fn backend_selection_parses_case_insensitively_and_rejects_unknown_values() {
        assert_eq!(GpuBackendSelection::default(), GpuBackendSelection::Auto);
        assert_eq!(
            GpuBackendSelection::parse("AUTO").expect("auto"),
            GpuBackendSelection::Auto
        );
        assert_eq!(
            GpuBackendSelection::parse(" xe ").expect("xe"),
            GpuBackendSelection::XeDirect
        );
        assert_eq!(
            GpuBackendSelection::parse("Xe_Direct").expect("xe_direct"),
            GpuBackendSelection::XeDirect
        );
        assert_eq!(
            GpuBackendSelection::parse("L0").expect("l0"),
            GpuBackendSelection::LevelZero
        );
        assert_eq!(
            GpuBackendSelection::parse("level_zero").expect("level_zero"),
            GpuBackendSelection::LevelZero
        );
        assert!(GpuBackendSelection::parse("vulkan").is_err());
        assert_eq!(ActiveGpuBackend::XeDirect.as_str(), "xe_direct");
        assert_eq!(ActiveGpuBackend::LevelZero.as_str(), "level_zero");
    }

    #[test]
    fn xe_direct_encodes_and_auto_routes_acm_g10_and_bmg_g21() {
        assert!(xe_direct_supports_arch("acm-g10"));
        assert!(xe_direct_supports_arch("bmg-g21"));
        assert!(!xe_direct_supports_arch("acm-g11"));
        assert!(!xe_direct_supports_arch("spir64"));
        assert!(!xe_direct_supports_arch(""));
        assert!(xe_direct_supports_arch_auto("acm-g10"));
        assert!(xe_direct_supports_arch_auto("bmg-g21"));
        assert!(!xe_direct_supports_arch_auto("acm-g11"));
        assert!(!xe_direct_supports_arch_auto("spir64"));
    }

    #[test]
    fn maps_xe_device_info_and_ordinals_without_level_zero() {
        use crate::xe_direct::uapi::{
            DrmXeEngineClassInstance, DrmXeGt, DrmXeMemRegion, DRM_XE_ENGINE_CLASS_COMPUTE,
            DRM_XE_ENGINE_CLASS_COPY, DRM_XE_MEM_REGION_CLASS_VRAM,
            DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM, DRM_XE_QUERY_GT_TYPE_MAIN,
        };
        use crate::xe_direct::XeGen;

        let raw = XeDeviceInfo {
            device_id: 0x56a0,
            revision: 0x0c,
            config_flags: DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM,
            min_alignment: 65536,
            va_bits: 48,
            max_exec_queue_priority: 2,
            gts: vec![DrmXeGt {
                gt_type: DRM_XE_QUERY_GT_TYPE_MAIN,
                reference_clock: 38_400_000,
                ..Default::default()
            }],
            mem_regions: vec![DrmXeMemRegion {
                mem_class: DRM_XE_MEM_REGION_CLASS_VRAM,
                instance: 1,
                min_page_size: 65536,
                total_size: 16 * 1024 * 1024 * 1024,
                ..Default::default()
            }],
            engines: vec![
                DrmXeEngineClassInstance {
                    engine_class: DRM_XE_ENGINE_CLASS_COMPUTE,
                    engine_instance: 0,
                    gt_id: 0,
                    pad: 0,
                },
                DrmXeEngineClassInstance {
                    engine_class: DRM_XE_ENGINE_CLASS_COPY,
                    engine_instance: 0,
                    gt_id: 0,
                    pad: 0,
                },
            ],
            hwconfig: Vec::new(),
            total_eus: 512,
            gen: XeGen::Gen125,
        };
        let info = device_info_from_xe(&raw, 2400);
        assert_eq!(info.vendor_id, 0x8086);
        assert_eq!(info.device_id, 0x56a0);
        assert_eq!(info.expected_device_arch(), Some("acm-g10"));
        assert_eq!(
            info.total_vram_bytes,
            xe_usable_vram_bytes(16 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            xe_usable_vram_bytes(8 * 1024 * 1024 * 1024),
            8 * 1024 * 1024 * 1024 - XE_DIRECT_MIN_VRAM_RESERVE_BYTES
        );
        assert_eq!(info.total_eus, 512);
        assert_eq!(info.core_clock_mhz, 2400);
        assert_eq!(info.timer_resolution, 38_400_000);
        assert_eq!(info.kernel_timestamp_valid_bits, 36);

        let ord = queue_ordinals_from_xe(&raw);
        assert_eq!(ord.compute, 0);
        assert_eq!(ord.copy, 1);
        assert!(ord.has_dedicated_bcs);
    }
}
