//! Safe RAII Level Zero context, GPU discovery, and Compute vs. BCS Copy ordinal selection.

use std::ffi::{c_void, CStr};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_command_queue_group_properties_t, ze_context_desc_t, ze_context_handle_t,
    ze_device_handle_t, ze_device_memory_properties_t, ze_device_properties_t, ze_device_uuid_t,
    ze_driver_extension_properties_t, ze_driver_handle_t, ze_driver_properties_t, ze_result_t,
    PfnZeCommandListGetNextCommandIdExp, PfnZeCommandListImmediateAppendCommandListsExp,
    PfnZeCommandListUpdateMutableCommandsExp, ZeLib, ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE,
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, ZE_DEVICE_TYPE_GPU,
    ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME, ZE_INIT_FLAG_GPU_ONLY, ZE_MAX_DEVICE_NAME,
    ZE_MAX_DEVICE_UUID_SIZE, ZE_MAX_EXTENSION_NAME, ZE_MUTABLE_COMMAND_LIST_EXP_NAME,
    ZE_MUTABLE_COMMAND_LIST_EXT_NAME, ZE_RESULT_SUCCESS,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, ZE_STRUCTURE_TYPE_CONTEXT_DESC,
    ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES, ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2,
    ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES,
};

/// Human-readable GPU device properties queried from Level Zero.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Device name reported by Level Zero (e.g. `Intel(R) Arc(TM) A770 Graphics`).
    pub name: String,
    /// PCI vendor ID (`0x8086` for Intel).
    pub vendor_id: u32,
    /// PCI device ID (e.g. `0x56a0` for Arc A770).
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
    /// Maps Intel PCI `(vendor_id, device_id)` to the expected `ocloc` / `.zebin_pack`
    /// AOT architecture tag (`"acm-g10"`, `"acm-g11"`, `"acm-g12"`, `"bmg-g21"`), or
    /// `None` for unrecognized GPUs.
    #[must_use]
    pub const fn expected_device_arch(&self) -> Option<&'static str> {
        if self.vendor_id != 0x8086 {
            return None;
        }
        match self.device_id {
            // Intel Arc Alchemist ACM-G10 (A770 / A750 / A580 / A770M / A730M / Flex 170)
            0x5690..=0x5692 | 0x56a0..=0x56a2 | 0x56b2 | 0x56b3 | 0x56c0 => Some("acm-g10"),
            // Intel Arc Alchemist ACM-G11 (A380 / A310 / A370M / A350M / Flex 140)
            0x5693..=0x5695 | 0x56a5..=0x56a6 | 0x56b0..=0x56b1 | 0x56c1 => Some("acm-g11"),
            // Intel Arc Alchemist ACM-G12 (A580 / A570M / A530M / Pro A60)
            0x5696..=0x5697 | 0x56a3..=0x56a4 | 0x56ba..=0x56bd | 0x56c2 => Some("acm-g12"),
            // Intel Arc Battlemage BMG-G21 (B580 / B570 / Pro B60 / Pro B50)
            0xe202..=0xe216 => Some("bmg-g21"),
            _ => None,
        }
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

pub(crate) struct ContextInner {
    pub(crate) lib: ZeLib,
    pub(crate) driver: ze_driver_handle_t,
    pub(crate) device: ze_device_handle_t,
    pub(crate) context: ze_context_handle_t,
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

// SAFETY: Level Zero context/driver/device handles are opaque driver objects safe to send across threads.
unsafe impl Send for ContextInner {}
// SAFETY: Level Zero context/device handles are thread-safe to share; mutable queues are synchronized at the Rust type level.
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        if !self.context.is_null() {
            // SAFETY: `self.context` is owned by `ContextInner` and destroyed once when
            // all child buffers, modules, command lists, and event pools have been dropped.
            unsafe {
                let _ = (self.lib.ze_context_destroy)(self.context);
            }
        }
    }
}

/// Shared, reference-counted Level Zero GPU context.
///
/// Cloning `L0Context` is cheap (`Arc` bump) and guarantees the underlying Level Zero
/// context outlives every buffer, module, command list, and event pool created from it.
#[derive(Clone)]
pub struct L0Context {
    pub(crate) inner: Arc<ContextInner>,
}

impl fmt::Debug for L0Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("L0Context")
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
    /// Initialize Level Zero via `libze_loader.so.1` and open the first available GPU device.
    pub fn new() -> L0Result<Self> {
        Self::with_device_index(0)
    }

    /// Initialize Level Zero and open the GPU at `device_index`.
    pub fn with_device_index(device_index: usize) -> L0Result<Self> {
        Self::from_lib(ZeLib::load_default()?, device_index)
    }

    fn from_lib(lib: ZeLib, device_index: usize) -> L0Result<Self> {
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

        let (driver, device, info) = gpu_devices
            .into_iter()
            .nth(device_index)
            .ok_or(L0Error::NoGpuDevice)?;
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

        Ok(Self {
            inner: Arc::new(ContextInner {
                lib,
                driver,
                device,
                context,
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
        })
    }

    /// Return static properties of the selected GPU device.
    pub fn device_info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// Return discovered Compute and BCS Copy queue group ordinals.
    pub fn queue_ordinals(&self) -> QueueOrdinals {
        self.inner.ordinals
    }

    /// Monotonic context-wide GPU command submission epoch.
    pub fn submit_epoch(&self) -> u64 {
        self.inner.sync.submit_epoch.load(Ordering::Acquire)
    }
    /// Returns `true` if any live [`ImmediateList`](crate::ImmediateList) has unsynchronized GPU work.
    pub fn has_in_flight_work(&self) -> bool {
        self.inner.sync.has_in_flight_since(0)
    }
    /// Returns `true` if any live command list has unsynchronized GPU work submitted after `since_epoch`.
    pub fn has_in_flight_work_since(&self, since_epoch: u64) -> bool {
        self.inner.sync.has_in_flight_since(since_epoch)
    }
    /// Cumulative buffer drops while unsynchronized GPU work submitted after allocation was in flight.
    pub fn unsynced_buffer_drops(&self) -> u64 {
        self.inner
            .sync
            .unsynced_buffer_drops
            .load(Ordering::Relaxed)
    }

    /// Enumerate all Level Zero extensions advertised by the active GPU driver.
    pub fn driver_extensions(&self) -> L0Result<Vec<DriverExtension>> {
        let init = ze_driver_extension_properties_t {
            name: [0; ZE_MAX_EXTENSION_NAME],
            version: 0,
        };
        let raw = ze_query_vec("zeDriverGetExtensionProperties", init, |c, p| {
            // SAFETY: `self.inner.driver` is valid; querying count (null `p`) or filling `p` with capacity `*c`.
            unsafe { (self.inner.lib.ze_driver_get_extension_properties)(self.inner.driver, c, p) }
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
        // SAFETY: Caller guarantees `F` matches the exported C ABI signature for `name`.
        let loader_fn = unsafe { self.inner.lib.try_load_sym::<F>(name.to_bytes_with_nul()) };
        if let Some(loader_fn) = loader_fn {
            return Some(loader_fn);
        }
        let mut addr: *mut c_void = ptr::null_mut();
        // SAFETY: `self.inner.driver` is a valid driver handle and `name` is NUL-terminated.
        let rc = unsafe {
            (self.inner.lib.ze_driver_get_extension_function_address)(
                self.inner.driver,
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

    /// Probe Level Zero driver support for command-list graph replay and mutable command lists.
    pub fn graph_capabilities(&self) -> L0Result<DriverGraphCaps> {
        let exts = self.driver_extensions()?;
        let find_ver = |target: &str| {
            exts.iter()
                .find(|ext| ext.name == target)
                .map(|ext| ext.version)
        };
        let immediate_append_exp_version = find_ver(ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME);
        let mutable_command_list_exp_version = find_ver(ZE_MUTABLE_COMMAND_LIST_EXP_NAME);
        let mutable_command_list_ext_version = find_ver(ZE_MUTABLE_COMMAND_LIST_EXT_NAME);
        // SAFETY: Each `Pfn*` type alias matches the exact `ze_api.h` C ABI for its symbol.
        let has_immediate_append_exp_fn = unsafe {
            self.resolve_extension_fn::<PfnZeCommandListImmediateAppendCommandListsExp>(
                c"zeCommandListImmediateAppendCommandListsExp",
            )
        }
        .is_some();
        // SAFETY: Each `Pfn*` type alias matches the exact `ze_api.h` C ABI for its symbol.
        let has_mutable_cmdlist_exp_fns = unsafe {
            self.resolve_extension_fn::<PfnZeCommandListGetNextCommandIdExp>(
                c"zeCommandListGetNextCommandIdExp",
            )
            .is_some()
                && self
                    .resolve_extension_fn::<PfnZeCommandListUpdateMutableCommandsExp>(
                        c"zeCommandListUpdateMutableCommandsExp",
                    )
                    .is_some()
        };
        Ok(DriverGraphCaps {
            immediate_append_exp_version,
            mutable_command_list_exp_version,
            mutable_command_list_ext_version,
            has_immediate_append_exp_fn,
            has_mutable_cmdlist_exp_fns,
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
}
