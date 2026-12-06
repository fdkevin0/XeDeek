//! Minimal Level Zero C ABI bindings loaded dynamically from `libze_loader.so.1`.
//!
//! All raw FFI types and `unsafe` symbol resolution are quarantined in this module.
//! Zero dependency on `libsycl` or `libur_loader`.

#![allow(
    non_camel_case_types,
    dead_code,
    reason = "Level Zero C ABI bindings mirror upstream ze_api.h symbols"
)]

use std::ffi::{c_char, c_void};

use libloading::Library;

use crate::error::{L0Error, L0Result};

/// Environment variable overriding the Level Zero loader shared library path.
pub const ZE_LOADER_ENV_VAR: &str = "XEDEEK_ZE_LOADER_PATH";
/// Standard soname resolved via `ld.so` / `LD_LIBRARY_PATH` search order.
pub const DEFAULT_ZE_LOADER_NAME: &str = "libze_loader.so.1";
/// Fallback shared library path on Debian/Ubuntu x86_64 systems.
pub const FALLBACK_DEBIAN_ZE_LOADER_PATH: &str = "/usr/lib/x86_64-linux-gnu/libze_loader.so.1";

pub type ze_result_t = u32;
pub type ze_structure_type_t = u32;
pub type ze_init_flags_t = u32;
pub type ze_device_type_t = u32;
pub type ze_device_property_flags_t = u32;
pub type ze_context_flags_t = u32;
pub type ze_command_queue_flags_t = u32;
pub type ze_command_queue_mode_t = u32;
pub type ze_command_queue_priority_t = u32;
pub type ze_command_queue_group_property_flags_t = u32;
pub type ze_command_list_flags_t = u32;
pub type ze_device_mem_alloc_flags_t = u32;
pub type ze_host_mem_alloc_flags_t = u32;
pub type ze_module_format_t = u32;
pub type ze_kernel_flags_t = u32;
pub type ze_kernel_indirect_access_flags_t = u32;
pub type ze_event_pool_flags_t = u32;
pub type ze_event_scope_flags_t = u32;

pub type ze_driver_handle_t = *mut c_void;
pub type ze_device_handle_t = *mut c_void;
pub type ze_context_handle_t = *mut c_void;
pub type ze_command_queue_handle_t = *mut c_void;
pub type ze_command_list_handle_t = *mut c_void;
pub type ze_fence_handle_t = *mut c_void;
pub type ze_module_handle_t = *mut c_void;
pub type ze_module_build_log_handle_t = *mut c_void;
pub type ze_kernel_handle_t = *mut c_void;
pub type ze_event_pool_handle_t = *mut c_void;
pub type ze_event_handle_t = *mut c_void;

pub use crate::error::ZE_RESULT_SUCCESS;
pub const ZE_RESULT_NOT_READY: ze_result_t = 1;

pub const ZE_INIT_FLAG_GPU_ONLY: ze_init_flags_t = 1 << 0;
pub const ZE_DEVICE_TYPE_GPU: ze_device_type_t = 1;
pub const ZE_MAX_DEVICE_UUID_SIZE: usize = 16;
pub const ZE_MAX_DEVICE_NAME: usize = 256;

pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2: ze_structure_type_t = 0x0002_0006;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: ze_structure_type_t = 0x6;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES: ze_structure_type_t = 0x7;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: ze_structure_type_t = 0xd;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: ze_structure_type_t = 0xe;
pub const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: ze_structure_type_t = 0x10;
pub const ZE_STRUCTURE_TYPE_EVENT_DESC: ze_structure_type_t = 0x11;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: ze_structure_type_t = 0x15;
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: ze_structure_type_t = 0x16;
pub const ZE_STRUCTURE_TYPE_MODULE_DESC: ze_structure_type_t = 0x1b;
pub const ZE_STRUCTURE_TYPE_KERNEL_DESC: ze_structure_type_t = 0x1d;

pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: ze_command_queue_group_property_flags_t =
    1 << 0;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: ze_command_queue_group_property_flags_t =
    1 << 1;

pub const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: ze_command_queue_flags_t = 1 << 1;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: ze_command_queue_mode_t = 2;
pub const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: ze_command_queue_priority_t = 0;

pub const ZE_MODULE_FORMAT_NATIVE: ze_module_format_t = 1;

pub const ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST: ze_kernel_indirect_access_flags_t = 1 << 0;
pub const ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE: ze_kernel_indirect_access_flags_t = 1 << 1;

pub const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: ze_event_pool_flags_t = 1 << 0;
pub const ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP: ze_event_pool_flags_t = 1 << 2;
pub const ZE_EVENT_SCOPE_FLAG_HOST: ze_event_scope_flags_t = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_uuid_t {
    pub id: [u8; ZE_MAX_DEVICE_UUID_SIZE],
}

#[repr(C)]
pub struct ze_device_properties_t {
    pub stype: ze_structure_type_t,
    pub p_next: *mut c_void,
    pub device_type: ze_device_type_t,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: ze_device_property_flags_t,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: ze_device_uuid_t,
    pub name: [c_char; ZE_MAX_DEVICE_NAME],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_command_queue_group_properties_t {
    pub stype: ze_structure_type_t,
    pub p_next: *mut c_void,
    pub flags: ze_command_queue_group_property_flags_t,
    pub max_memory_fill_pattern_size: usize,
    pub num_queues: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_device_memory_properties_t {
    pub stype: ze_structure_type_t,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_clock_rate: u32,
    pub max_bus_width: u32,
    pub total_size: u64,
    pub name: [c_char; ZE_MAX_DEVICE_NAME],
}

#[repr(C)]
pub struct ze_context_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub flags: ze_context_flags_t,
}

#[repr(C)]
pub struct ze_command_queue_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: ze_command_queue_flags_t,
    pub mode: ze_command_queue_mode_t,
    pub priority: ze_command_queue_priority_t,
}

#[repr(C)]
pub struct ze_command_list_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub command_queue_group_ordinal: u32,
    pub flags: ze_command_list_flags_t,
}

#[repr(C)]
pub struct ze_device_mem_alloc_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub flags: ze_device_mem_alloc_flags_t,
    pub ordinal: u32,
}

#[repr(C)]
pub struct ze_host_mem_alloc_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub flags: ze_host_mem_alloc_flags_t,
}

#[repr(C)]
pub struct ze_module_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub format: ze_module_format_t,
    pub input_size: usize,
    pub p_input_module: *const u8,
    pub p_build_flags: *const c_char,
    pub p_constants: *const c_void,
}

#[repr(C)]
pub struct ze_kernel_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub flags: ze_kernel_flags_t,
    pub p_kernel_name: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ze_group_count_t {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[repr(C)]
pub struct ze_event_pool_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub flags: ze_event_pool_flags_t,
    pub count: u32,
}

#[repr(C)]
pub struct ze_event_desc_t {
    pub stype: ze_structure_type_t,
    pub p_next: *const c_void,
    pub index: u32,
    pub signal: ze_event_scope_flags_t,
    pub wait: ze_event_scope_flags_t,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ze_kernel_timestamp_data_t {
    pub kernel_start: u64,
    pub kernel_end: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ze_kernel_timestamp_result_t {
    pub global: ze_kernel_timestamp_data_t,
    pub context: ze_kernel_timestamp_data_t,
}

pub type PfnZeInit = unsafe extern "C" fn(ze_init_flags_t) -> ze_result_t;
pub type PfnZeDriverGet = unsafe extern "C" fn(*mut u32, *mut ze_driver_handle_t) -> ze_result_t;
pub type PfnZeDeviceGet =
    unsafe extern "C" fn(ze_driver_handle_t, *mut u32, *mut ze_device_handle_t) -> ze_result_t;
pub type PfnZeDeviceGetProperties =
    unsafe extern "C" fn(ze_device_handle_t, *mut ze_device_properties_t) -> ze_result_t;
pub type PfnZeDeviceGetCommandQueueGroupProperties = unsafe extern "C" fn(
    ze_device_handle_t,
    *mut u32,
    *mut ze_command_queue_group_properties_t,
) -> ze_result_t;
pub type PfnZeDeviceGetMemoryProperties = unsafe extern "C" fn(
    ze_device_handle_t,
    *mut u32,
    *mut ze_device_memory_properties_t,
) -> ze_result_t;
pub type PfnZeContextCreate = unsafe extern "C" fn(
    ze_driver_handle_t,
    *const ze_context_desc_t,
    *mut ze_context_handle_t,
) -> ze_result_t;
pub type PfnZeContextDestroy = unsafe extern "C" fn(ze_context_handle_t) -> ze_result_t;
pub type PfnZeMemAllocDevice = unsafe extern "C" fn(
    ze_context_handle_t,
    *const ze_device_mem_alloc_desc_t,
    usize,
    usize,
    ze_device_handle_t,
    *mut *mut c_void,
) -> ze_result_t;
pub type PfnZeMemAllocHost = unsafe extern "C" fn(
    ze_context_handle_t,
    *const ze_host_mem_alloc_desc_t,
    usize,
    usize,
    *mut *mut c_void,
) -> ze_result_t;
pub type PfnZeMemFree = unsafe extern "C" fn(ze_context_handle_t, *mut c_void) -> ze_result_t;
pub type PfnZeContextMakeMemoryResident = unsafe extern "C" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    *mut c_void,
    usize,
) -> ze_result_t;
pub type PfnZeContextEvictMemory = unsafe extern "C" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    *mut c_void,
    usize,
) -> ze_result_t;
pub type PfnZeModuleCreate = unsafe extern "C" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    *const ze_module_desc_t,
    *mut ze_module_handle_t,
    *mut ze_module_build_log_handle_t,
) -> ze_result_t;
pub type PfnZeModuleDestroy = unsafe extern "C" fn(ze_module_handle_t) -> ze_result_t;
pub type PfnZeModuleBuildLogGetString =
    unsafe extern "C" fn(ze_module_build_log_handle_t, *mut usize, *mut c_char) -> ze_result_t;
pub type PfnZeModuleBuildLogDestroy =
    unsafe extern "C" fn(ze_module_build_log_handle_t) -> ze_result_t;
pub type PfnZeKernelCreate = unsafe extern "C" fn(
    ze_module_handle_t,
    *const ze_kernel_desc_t,
    *mut ze_kernel_handle_t,
) -> ze_result_t;
pub type PfnZeKernelDestroy = unsafe extern "C" fn(ze_kernel_handle_t) -> ze_result_t;
pub type PfnZeKernelSetGroupSize =
    unsafe extern "C" fn(ze_kernel_handle_t, u32, u32, u32) -> ze_result_t;
pub type PfnZeKernelSetArgumentValue =
    unsafe extern "C" fn(ze_kernel_handle_t, u32, usize, *const c_void) -> ze_result_t;
pub type PfnZeKernelSetIndirectAccess =
    unsafe extern "C" fn(ze_kernel_handle_t, ze_kernel_indirect_access_flags_t) -> ze_result_t;
pub type PfnZeCommandQueueCreate = unsafe extern "C" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    *const ze_command_queue_desc_t,
    *mut ze_command_queue_handle_t,
) -> ze_result_t;
pub type PfnZeCommandQueueDestroy = unsafe extern "C" fn(ze_command_queue_handle_t) -> ze_result_t;
pub type PfnZeCommandQueueExecuteCommandLists = unsafe extern "C" fn(
    ze_command_queue_handle_t,
    u32,
    *mut ze_command_list_handle_t,
    ze_fence_handle_t,
) -> ze_result_t;
pub type PfnZeCommandQueueSynchronize =
    unsafe extern "C" fn(ze_command_queue_handle_t, u64) -> ze_result_t;
pub type PfnZeCommandListCreate = unsafe extern "C" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    *const ze_command_list_desc_t,
    *mut ze_command_list_handle_t,
) -> ze_result_t;
pub type PfnZeCommandListCreateImmediate = unsafe extern "C" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    *const ze_command_queue_desc_t,
    *mut ze_command_list_handle_t,
) -> ze_result_t;
pub type PfnZeCommandListDestroy = unsafe extern "C" fn(ze_command_list_handle_t) -> ze_result_t;
pub type PfnZeCommandListClose = unsafe extern "C" fn(ze_command_list_handle_t) -> ze_result_t;
pub type PfnZeCommandListReset = unsafe extern "C" fn(ze_command_list_handle_t) -> ze_result_t;
pub type PfnZeCommandListHostSynchronize =
    unsafe extern "C" fn(ze_command_list_handle_t, u64) -> ze_result_t;
pub type PfnZeCommandListAppendBarrier = unsafe extern "C" fn(
    ze_command_list_handle_t,
    ze_event_handle_t,
    u32,
    *mut ze_event_handle_t,
) -> ze_result_t;
pub type PfnZeCommandListAppendLaunchKernel = unsafe extern "C" fn(
    ze_command_list_handle_t,
    ze_kernel_handle_t,
    *const ze_group_count_t,
    ze_event_handle_t,
    u32,
    *mut ze_event_handle_t,
) -> ze_result_t;
pub type PfnZeCommandListAppendMemoryCopy = unsafe extern "C" fn(
    ze_command_list_handle_t,
    *mut c_void,
    *const c_void,
    usize,
    ze_event_handle_t,
    u32,
    *mut ze_event_handle_t,
) -> ze_result_t;
pub type PfnZeCommandListAppendMemoryFill = unsafe extern "C" fn(
    ze_command_list_handle_t,
    *mut c_void,
    *const c_void,
    usize,
    usize,
    ze_event_handle_t,
    u32,
    *mut ze_event_handle_t,
) -> ze_result_t;
pub type PfnZeEventPoolCreate = unsafe extern "C" fn(
    ze_context_handle_t,
    *const ze_event_pool_desc_t,
    u32,
    *mut ze_device_handle_t,
    *mut ze_event_pool_handle_t,
) -> ze_result_t;
pub type PfnZeEventPoolDestroy = unsafe extern "C" fn(ze_event_pool_handle_t) -> ze_result_t;
pub type PfnZeEventCreate = unsafe extern "C" fn(
    ze_event_pool_handle_t,
    *const ze_event_desc_t,
    *mut ze_event_handle_t,
) -> ze_result_t;
pub type PfnZeEventDestroy = unsafe extern "C" fn(ze_event_handle_t) -> ze_result_t;
pub type PfnZeEventQueryStatus = unsafe extern "C" fn(ze_event_handle_t) -> ze_result_t;
pub type PfnZeEventHostSynchronize = unsafe extern "C" fn(ze_event_handle_t, u64) -> ze_result_t;
pub type PfnZeEventHostReset = unsafe extern "C" fn(ze_event_handle_t) -> ze_result_t;
pub type PfnZeEventQueryKernelTimestamp =
    unsafe extern "C" fn(ze_event_handle_t, *mut ze_kernel_timestamp_result_t) -> ze_result_t;

/// Dynamically loaded Level Zero C API function table.
///
/// The `Library` handle is retained for the lifetime of this struct so all
/// resolved function pointers remain valid.
pub(crate) struct ZeLib {
    _lib: Library,
    pub ze_init: PfnZeInit,
    pub ze_driver_get: PfnZeDriverGet,
    pub ze_device_get: PfnZeDeviceGet,
    pub ze_device_get_properties: PfnZeDeviceGetProperties,
    pub ze_device_get_command_queue_group_properties: PfnZeDeviceGetCommandQueueGroupProperties,
    pub ze_device_get_memory_properties: PfnZeDeviceGetMemoryProperties,
    pub ze_context_create: PfnZeContextCreate,
    pub ze_context_destroy: PfnZeContextDestroy,
    pub ze_mem_alloc_device: PfnZeMemAllocDevice,
    pub ze_mem_alloc_host: PfnZeMemAllocHost,
    pub ze_mem_free: PfnZeMemFree,
    pub ze_context_make_memory_resident: PfnZeContextMakeMemoryResident,
    pub ze_context_evict_memory: PfnZeContextEvictMemory,
    pub ze_module_create: PfnZeModuleCreate,
    pub ze_module_destroy: PfnZeModuleDestroy,
    pub ze_module_build_log_get_string: PfnZeModuleBuildLogGetString,
    pub ze_module_build_log_destroy: PfnZeModuleBuildLogDestroy,
    pub ze_kernel_create: PfnZeKernelCreate,
    pub ze_kernel_destroy: PfnZeKernelDestroy,
    pub ze_kernel_set_group_size: PfnZeKernelSetGroupSize,
    pub ze_kernel_set_argument_value: PfnZeKernelSetArgumentValue,
    pub ze_kernel_set_indirect_access: PfnZeKernelSetIndirectAccess,
    pub ze_command_queue_create: PfnZeCommandQueueCreate,
    pub ze_command_queue_destroy: PfnZeCommandQueueDestroy,
    pub ze_command_queue_execute_command_lists: PfnZeCommandQueueExecuteCommandLists,
    pub ze_command_queue_synchronize: PfnZeCommandQueueSynchronize,
    pub ze_command_list_create: PfnZeCommandListCreate,
    pub ze_command_list_create_immediate: PfnZeCommandListCreateImmediate,
    pub ze_command_list_destroy: PfnZeCommandListDestroy,
    pub ze_command_list_close: PfnZeCommandListClose,
    pub ze_command_list_reset: PfnZeCommandListReset,
    pub ze_command_list_host_synchronize: PfnZeCommandListHostSynchronize,
    pub ze_command_list_append_barrier: PfnZeCommandListAppendBarrier,
    pub ze_command_list_append_launch_kernel: PfnZeCommandListAppendLaunchKernel,
    pub ze_command_list_append_memory_copy: PfnZeCommandListAppendMemoryCopy,
    pub ze_command_list_append_memory_fill: PfnZeCommandListAppendMemoryFill,
    pub ze_event_pool_create: PfnZeEventPoolCreate,
    pub ze_event_pool_destroy: PfnZeEventPoolDestroy,
    pub ze_event_create: PfnZeEventCreate,
    pub ze_event_destroy: PfnZeEventDestroy,
    pub ze_event_query_status: PfnZeEventQueryStatus,
    pub ze_event_host_synchronize: PfnZeEventHostSynchronize,
    pub ze_event_host_reset: PfnZeEventHostReset,
    pub ze_event_query_kernel_timestamp: PfnZeEventQueryKernelTimestamp,
}

// SAFETY: Level Zero C API function pointers are stateless and thread-safe to transfer across threads.
unsafe impl Send for ZeLib {}
// SAFETY: Level Zero C API function pointers are immutable and thread-safe to invoke concurrently.
unsafe impl Sync for ZeLib {}

fn load_sym<T: Copy>(lib: &Library, path: &str, name: &[u8]) -> L0Result<T> {
    // SAFETY: Caller supplies the exact C ABI function pointer type matching `ze_api.h`.
    unsafe {
        lib.get::<T>(name)
            .map(|sym| *sym)
            .map_err(|e| L0Error::LibraryLoad {
                path: path.to_owned(),
                message: format!(
                    "symbol `{}`: {e}",
                    String::from_utf8_lossy(name).trim_end_matches('\0')
                ),
            })
    }
}

impl ZeLib {
    /// Load `libze_loader.so.1` honoring `XEDEEK_ZE_LOADER_PATH`, then standard `ld.so`
    /// (`LD_LIBRARY_PATH` / system search order), falling back to the Debian multiarch path.
    pub fn load_default() -> L0Result<Self> {
        if let Ok(explicit) = std::env::var(ZE_LOADER_ENV_VAR) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return Self::load_from(trimmed);
            }
        }
        Self::load_from(DEFAULT_ZE_LOADER_NAME)
            .or_else(|_| Self::load_from(FALLBACK_DEBIAN_ZE_LOADER_PATH))
    }

    /// Load `libze_loader` from an explicit shared library path.
    pub fn load_from(path: &str) -> L0Result<Self> {
        // SAFETY: Loading the system Level Zero loader shared library.
        let lib = unsafe { Library::new(path) }.map_err(|e| L0Error::LibraryLoad {
            path: path.to_owned(),
            message: e.to_string(),
        })?;

        Ok(Self {
            ze_init: load_sym(&lib, path, b"zeInit\0")?,
            ze_driver_get: load_sym(&lib, path, b"zeDriverGet\0")?,
            ze_device_get: load_sym(&lib, path, b"zeDeviceGet\0")?,
            ze_device_get_properties: load_sym(&lib, path, b"zeDeviceGetProperties\0")?,
            ze_device_get_command_queue_group_properties: load_sym(
                &lib,
                path,
                b"zeDeviceGetCommandQueueGroupProperties\0",
            )?,
            ze_device_get_memory_properties: load_sym(
                &lib,
                path,
                b"zeDeviceGetMemoryProperties\0",
            )?,
            ze_context_create: load_sym(&lib, path, b"zeContextCreate\0")?,
            ze_context_destroy: load_sym(&lib, path, b"zeContextDestroy\0")?,
            ze_mem_alloc_device: load_sym(&lib, path, b"zeMemAllocDevice\0")?,
            ze_mem_alloc_host: load_sym(&lib, path, b"zeMemAllocHost\0")?,
            ze_mem_free: load_sym(&lib, path, b"zeMemFree\0")?,
            ze_context_make_memory_resident: load_sym(
                &lib,
                path,
                b"zeContextMakeMemoryResident\0",
            )?,
            ze_context_evict_memory: load_sym(&lib, path, b"zeContextEvictMemory\0")?,
            ze_module_create: load_sym(&lib, path, b"zeModuleCreate\0")?,
            ze_module_destroy: load_sym(&lib, path, b"zeModuleDestroy\0")?,
            ze_module_build_log_get_string: load_sym(&lib, path, b"zeModuleBuildLogGetString\0")?,
            ze_module_build_log_destroy: load_sym(&lib, path, b"zeModuleBuildLogDestroy\0")?,
            ze_kernel_create: load_sym(&lib, path, b"zeKernelCreate\0")?,
            ze_kernel_destroy: load_sym(&lib, path, b"zeKernelDestroy\0")?,
            ze_kernel_set_group_size: load_sym(&lib, path, b"zeKernelSetGroupSize\0")?,
            ze_kernel_set_argument_value: load_sym(&lib, path, b"zeKernelSetArgumentValue\0")?,
            ze_kernel_set_indirect_access: load_sym(&lib, path, b"zeKernelSetIndirectAccess\0")?,
            ze_command_queue_create: load_sym(&lib, path, b"zeCommandQueueCreate\0")?,
            ze_command_queue_destroy: load_sym(&lib, path, b"zeCommandQueueDestroy\0")?,
            ze_command_queue_execute_command_lists: load_sym(
                &lib,
                path,
                b"zeCommandQueueExecuteCommandLists\0",
            )?,
            ze_command_queue_synchronize: load_sym(&lib, path, b"zeCommandQueueSynchronize\0")?,
            ze_command_list_create: load_sym(&lib, path, b"zeCommandListCreate\0")?,
            ze_command_list_create_immediate: load_sym(
                &lib,
                path,
                b"zeCommandListCreateImmediate\0",
            )?,
            ze_command_list_destroy: load_sym(&lib, path, b"zeCommandListDestroy\0")?,
            ze_command_list_close: load_sym(&lib, path, b"zeCommandListClose\0")?,
            ze_command_list_reset: load_sym(&lib, path, b"zeCommandListReset\0")?,
            ze_command_list_host_synchronize: load_sym(
                &lib,
                path,
                b"zeCommandListHostSynchronize\0",
            )?,
            ze_command_list_append_barrier: load_sym(&lib, path, b"zeCommandListAppendBarrier\0")?,
            ze_command_list_append_launch_kernel: load_sym(
                &lib,
                path,
                b"zeCommandListAppendLaunchKernel\0",
            )?,
            ze_command_list_append_memory_copy: load_sym(
                &lib,
                path,
                b"zeCommandListAppendMemoryCopy\0",
            )?,
            ze_command_list_append_memory_fill: load_sym(
                &lib,
                path,
                b"zeCommandListAppendMemoryFill\0",
            )?,
            ze_event_pool_create: load_sym(&lib, path, b"zeEventPoolCreate\0")?,
            ze_event_pool_destroy: load_sym(&lib, path, b"zeEventPoolDestroy\0")?,
            ze_event_create: load_sym(&lib, path, b"zeEventCreate\0")?,
            ze_event_destroy: load_sym(&lib, path, b"zeEventDestroy\0")?,
            ze_event_query_status: load_sym(&lib, path, b"zeEventQueryStatus\0")?,
            ze_event_host_synchronize: load_sym(&lib, path, b"zeEventHostSynchronize\0")?,
            ze_event_host_reset: load_sym(&lib, path, b"zeEventHostReset\0")?,
            ze_event_query_kernel_timestamp: load_sym(
                &lib,
                path,
                b"zeEventQueryKernelTimestamp\0",
            )?,
            _lib: lib,
        })
    }
}
