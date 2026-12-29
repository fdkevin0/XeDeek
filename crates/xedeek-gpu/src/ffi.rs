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
pub(crate) const ZE_LOADER_ENV_VAR: &str = "XEDEEK_ZE_LOADER_PATH";
/// Standard soname resolved via `ld.so` / `LD_LIBRARY_PATH` search order.
pub(crate) const DEFAULT_ZE_LOADER_NAME: &str = "libze_loader.so.1";
/// Fallback shared library path on Debian/Ubuntu x86_64 systems.
pub(crate) const FALLBACK_DEBIAN_ZE_LOADER_PATH: &str =
    "/usr/lib/x86_64-linux-gnu/libze_loader.so.1";

macro_rules! ze_type_aliases {
    ($ty:ty => $($name:ident),* $(,)?) => {
        $(pub(crate) type $name = $ty;)*
    };
}

ze_type_aliases!(u32 =>
    ze_result_t, ze_structure_type_t, ze_init_flags_t, ze_device_type_t,
    ze_device_property_flags_t, ze_context_flags_t, ze_command_queue_flags_t,
    ze_command_queue_mode_t, ze_command_queue_priority_t,
    ze_command_queue_group_property_flags_t, ze_command_list_flags_t,
    ze_device_mem_alloc_flags_t, ze_host_mem_alloc_flags_t, ze_module_format_t,
    ze_kernel_flags_t, ze_kernel_indirect_access_flags_t, ze_event_pool_flags_t,
    ze_event_scope_flags_t,
);

ze_type_aliases!(*mut c_void =>
    ze_driver_handle_t, ze_device_handle_t, ze_context_handle_t,
    ze_command_queue_handle_t, ze_command_list_handle_t, ze_fence_handle_t,
    ze_module_handle_t, ze_module_build_log_handle_t, ze_kernel_handle_t,
    ze_event_pool_handle_t, ze_event_handle_t,
);

pub(crate) use crate::error::ZE_RESULT_SUCCESS;
pub(crate) const ZE_RESULT_NOT_READY: ze_result_t = 1;

pub(crate) const ZE_INIT_FLAG_GPU_ONLY: ze_init_flags_t = 1 << 0;
pub(crate) const ZE_DEVICE_TYPE_GPU: ze_device_type_t = 1;
pub(crate) const ZE_MAX_DEVICE_UUID_SIZE: usize = 16;
pub(crate) const ZE_MAX_DEVICE_NAME: usize = 256;
pub(crate) const ZE_MAX_EXTENSION_NAME: usize = 256;

/// Extension name for Level Zero immediate command-list append (`zeCommandListImmediateAppendCommandListsExp`).
pub(crate) const ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME: &str =
    "ZE_experimental_immediate_command_list_append";

pub(crate) const ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES: ze_structure_type_t = 0x1;
pub(crate) const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2: ze_structure_type_t = 0x0002_0006;
pub(crate) const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: ze_structure_type_t = 0x6;
pub(crate) const ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES: ze_structure_type_t = 0x7;
pub(crate) const ZE_STRUCTURE_TYPE_CONTEXT_DESC: ze_structure_type_t = 0xd;
pub(crate) const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: ze_structure_type_t = 0xe;
pub(crate) const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: ze_structure_type_t = 0xf;
pub(crate) const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: ze_structure_type_t = 0x10;
pub(crate) const ZE_STRUCTURE_TYPE_EVENT_DESC: ze_structure_type_t = 0x11;
pub(crate) const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: ze_structure_type_t = 0x15;
pub(crate) const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: ze_structure_type_t = 0x16;
pub(crate) const ZE_STRUCTURE_TYPE_MODULE_DESC: ze_structure_type_t = 0x1b;
pub(crate) const ZE_STRUCTURE_TYPE_KERNEL_DESC: ze_structure_type_t = 0x1d;

pub(crate) const ZE_COMMAND_LIST_FLAG_IN_ORDER: ze_command_list_flags_t = 1 << 3;

pub(crate) const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE:
    ze_command_queue_group_property_flags_t = 1 << 0;
pub(crate) const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY:
    ze_command_queue_group_property_flags_t = 1 << 1;

pub(crate) const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: ze_command_queue_flags_t = 1 << 1;
pub(crate) const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: ze_command_queue_mode_t = 2;
pub(crate) const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: ze_command_queue_priority_t = 0;

pub(crate) const ZE_MODULE_FORMAT_IL_SPIRV: ze_module_format_t = 0;
pub(crate) const ZE_MODULE_FORMAT_NATIVE: ze_module_format_t = 1;

pub(crate) const ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST: ze_kernel_indirect_access_flags_t = 1 << 0;
pub(crate) const ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE: ze_kernel_indirect_access_flags_t = 1 << 1;

pub(crate) const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: ze_event_pool_flags_t = 1 << 0;
pub(crate) const ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP: ze_event_pool_flags_t = 1 << 2;
pub(crate) const ZE_EVENT_SCOPE_FLAG_HOST: ze_event_scope_flags_t = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ze_device_uuid_t {
    pub(crate) id: [u8; ZE_MAX_DEVICE_UUID_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ze_driver_properties_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *mut c_void,
    pub(crate) uuid: ze_device_uuid_t,
    pub(crate) driver_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ze_driver_extension_properties_t {
    pub(crate) name: [c_char; ZE_MAX_EXTENSION_NAME],
    pub(crate) version: u32,
}

pub(crate) type PfnZeCommandListImmediateAppendCommandListsExp =
    unsafe extern "C" fn(
        ze_command_list_handle_t,
        u32,
        *mut ze_command_list_handle_t,
        ze_event_handle_t,
        u32,
        *mut ze_event_handle_t,
    ) -> ze_result_t;

#[repr(C)]
pub(crate) struct ze_device_properties_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *mut c_void,
    pub(crate) device_type: ze_device_type_t,
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) flags: ze_device_property_flags_t,
    pub(crate) subdevice_id: u32,
    pub(crate) core_clock_rate: u32,
    pub(crate) max_mem_alloc_size: u64,
    pub(crate) max_hardware_contexts: u32,
    pub(crate) max_command_queue_priority: u32,
    pub(crate) num_threads_per_eu: u32,
    pub(crate) physical_eu_simd_width: u32,
    pub(crate) num_eus_per_subslice: u32,
    pub(crate) num_subslices_per_slice: u32,
    pub(crate) num_slices: u32,
    pub(crate) timer_resolution: u64,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) kernel_timestamp_valid_bits: u32,
    pub(crate) uuid: ze_device_uuid_t,
    pub(crate) name: [c_char; ZE_MAX_DEVICE_NAME],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ze_command_queue_group_properties_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *mut c_void,
    pub(crate) flags: ze_command_queue_group_property_flags_t,
    pub(crate) max_memory_fill_pattern_size: usize,
    pub(crate) num_queues: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ze_device_memory_properties_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *mut c_void,
    pub(crate) flags: u32,
    pub(crate) max_clock_rate: u32,
    pub(crate) max_bus_width: u32,
    pub(crate) total_size: u64,
    pub(crate) name: [c_char; ZE_MAX_DEVICE_NAME],
}

#[repr(C)]
pub(crate) struct ze_context_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: ze_context_flags_t,
}

#[repr(C)]
pub(crate) struct ze_command_queue_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) ordinal: u32,
    pub(crate) index: u32,
    pub(crate) flags: ze_command_queue_flags_t,
    pub(crate) mode: ze_command_queue_mode_t,
    pub(crate) priority: ze_command_queue_priority_t,
}

#[repr(C)]
pub(crate) struct ze_command_list_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) command_queue_group_ordinal: u32,
    pub(crate) flags: ze_command_list_flags_t,
}

#[repr(C)]
pub(crate) struct ze_device_mem_alloc_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: ze_device_mem_alloc_flags_t,
    pub(crate) ordinal: u32,
}

#[repr(C)]
pub(crate) struct ze_host_mem_alloc_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: ze_host_mem_alloc_flags_t,
}

#[repr(C)]
pub(crate) struct ze_module_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) format: ze_module_format_t,
    pub(crate) input_size: usize,
    pub(crate) p_input_module: *const u8,
    pub(crate) p_build_flags: *const c_char,
    pub(crate) p_constants: *const c_void,
}

#[repr(C)]
pub(crate) struct ze_kernel_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: ze_kernel_flags_t,
    pub(crate) p_kernel_name: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ze_group_count_t {
    pub(crate) group_count_x: u32,
    pub(crate) group_count_y: u32,
    pub(crate) group_count_z: u32,
}

#[repr(C)]
pub(crate) struct ze_event_pool_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: ze_event_pool_flags_t,
    pub(crate) count: u32,
}

#[repr(C)]
pub(crate) struct ze_event_desc_t {
    pub(crate) stype: ze_structure_type_t,
    pub(crate) p_next: *const c_void,
    pub(crate) index: u32,
    pub(crate) signal: ze_event_scope_flags_t,
    pub(crate) wait: ze_event_scope_flags_t,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ze_kernel_timestamp_data_t {
    pub(crate) kernel_start: u64,
    pub(crate) kernel_end: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ze_kernel_timestamp_result_t {
    pub(crate) global: ze_kernel_timestamp_data_t,
    pub(crate) context: ze_kernel_timestamp_data_t,
}

macro_rules! define_ze_lib {
    (
        $(
            $field:ident : $sym:literal => fn($($arg:ty),* $(,)?) -> ze_result_t;
        )*
    ) => {
        /// Dynamically loaded Level Zero C API function table.
        ///
        /// The `Library` handle is retained for the lifetime of this struct so all
        /// resolved function pointers remain valid.
        pub(crate) struct ZeLib {
            _lib: Library,
            $(pub(crate) $field: unsafe extern "C" fn($($arg),*) -> ze_result_t,)*
        }

        impl ZeLib {
            fn load_table(lib: Library, path: &str) -> L0Result<Self> {
                Ok(Self {
                    // SAFETY: Every `$sym` and C function signature in `define_ze_lib!` matches
                    // Level Zero `ze_api.h` ABI.
                    $($field: unsafe { load_sym(&lib, path, $sym)? },)*
                    _lib: lib,
                })
            }
        }
    };
}

define_ze_lib! {
    ze_init: b"zeInit\0" => fn(ze_init_flags_t) -> ze_result_t;
    ze_driver_get: b"zeDriverGet\0" => fn(*mut u32, *mut ze_driver_handle_t) -> ze_result_t;
    ze_driver_get_properties: b"zeDriverGetProperties\0" => fn(ze_driver_handle_t, *mut ze_driver_properties_t) -> ze_result_t;
    ze_driver_get_extension_properties: b"zeDriverGetExtensionProperties\0" => fn(ze_driver_handle_t, *mut u32, *mut ze_driver_extension_properties_t) -> ze_result_t;
    ze_driver_get_extension_function_address: b"zeDriverGetExtensionFunctionAddress\0" => fn(ze_driver_handle_t, *const c_char, *mut *mut c_void) -> ze_result_t;
    ze_device_get: b"zeDeviceGet\0" => fn(ze_driver_handle_t, *mut u32, *mut ze_device_handle_t) -> ze_result_t;
    ze_device_get_properties: b"zeDeviceGetProperties\0" => fn(ze_device_handle_t, *mut ze_device_properties_t) -> ze_result_t;
    ze_device_get_command_queue_group_properties: b"zeDeviceGetCommandQueueGroupProperties\0" => fn(ze_device_handle_t, *mut u32, *mut ze_command_queue_group_properties_t) -> ze_result_t;
    ze_device_get_memory_properties: b"zeDeviceGetMemoryProperties\0" => fn(ze_device_handle_t, *mut u32, *mut ze_device_memory_properties_t) -> ze_result_t;
    ze_context_create: b"zeContextCreate\0" => fn(ze_driver_handle_t, *const ze_context_desc_t, *mut ze_context_handle_t) -> ze_result_t;
    ze_context_destroy: b"zeContextDestroy\0" => fn(ze_context_handle_t) -> ze_result_t;
    ze_mem_alloc_device: b"zeMemAllocDevice\0" => fn(ze_context_handle_t, *const ze_device_mem_alloc_desc_t, usize, usize, ze_device_handle_t, *mut *mut c_void) -> ze_result_t;
    ze_mem_alloc_host: b"zeMemAllocHost\0" => fn(ze_context_handle_t, *const ze_host_mem_alloc_desc_t, usize, usize, *mut *mut c_void) -> ze_result_t;
    ze_mem_free: b"zeMemFree\0" => fn(ze_context_handle_t, *mut c_void) -> ze_result_t;
    ze_context_make_memory_resident: b"zeContextMakeMemoryResident\0" => fn(ze_context_handle_t, ze_device_handle_t, *mut c_void, usize) -> ze_result_t;
    ze_context_evict_memory: b"zeContextEvictMemory\0" => fn(ze_context_handle_t, ze_device_handle_t, *mut c_void, usize) -> ze_result_t;
    ze_module_create: b"zeModuleCreate\0" => fn(ze_context_handle_t, ze_device_handle_t, *const ze_module_desc_t, *mut ze_module_handle_t, *mut ze_module_build_log_handle_t) -> ze_result_t;
    ze_module_destroy: b"zeModuleDestroy\0" => fn(ze_module_handle_t) -> ze_result_t;
    ze_module_get_native_binary: b"zeModuleGetNativeBinary\0" => fn(ze_module_handle_t, *mut usize, *mut u8) -> ze_result_t;
    ze_module_build_log_get_string: b"zeModuleBuildLogGetString\0" => fn(ze_module_build_log_handle_t, *mut usize, *mut c_char) -> ze_result_t;
    ze_module_build_log_destroy: b"zeModuleBuildLogDestroy\0" => fn(ze_module_build_log_handle_t) -> ze_result_t;
    ze_kernel_create: b"zeKernelCreate\0" => fn(ze_module_handle_t, *const ze_kernel_desc_t, *mut ze_kernel_handle_t) -> ze_result_t;
    ze_kernel_destroy: b"zeKernelDestroy\0" => fn(ze_kernel_handle_t) -> ze_result_t;
    ze_kernel_set_group_size: b"zeKernelSetGroupSize\0" => fn(ze_kernel_handle_t, u32, u32, u32) -> ze_result_t;
    ze_kernel_set_argument_value: b"zeKernelSetArgumentValue\0" => fn(ze_kernel_handle_t, u32, usize, *const c_void) -> ze_result_t;
    ze_kernel_set_indirect_access: b"zeKernelSetIndirectAccess\0" => fn(ze_kernel_handle_t, ze_kernel_indirect_access_flags_t) -> ze_result_t;
    ze_command_queue_create: b"zeCommandQueueCreate\0" => fn(ze_context_handle_t, ze_device_handle_t, *const ze_command_queue_desc_t, *mut ze_command_queue_handle_t) -> ze_result_t;
    ze_command_queue_destroy: b"zeCommandQueueDestroy\0" => fn(ze_command_queue_handle_t) -> ze_result_t;
    ze_command_queue_execute_command_lists: b"zeCommandQueueExecuteCommandLists\0" => fn(ze_command_queue_handle_t, u32, *mut ze_command_list_handle_t, ze_fence_handle_t) -> ze_result_t;
    ze_command_queue_synchronize: b"zeCommandQueueSynchronize\0" => fn(ze_command_queue_handle_t, u64) -> ze_result_t;
    ze_command_list_create: b"zeCommandListCreate\0" => fn(ze_context_handle_t, ze_device_handle_t, *const ze_command_list_desc_t, *mut ze_command_list_handle_t) -> ze_result_t;
    ze_command_list_create_immediate: b"zeCommandListCreateImmediate\0" => fn(ze_context_handle_t, ze_device_handle_t, *const ze_command_queue_desc_t, *mut ze_command_list_handle_t) -> ze_result_t;
    ze_command_list_destroy: b"zeCommandListDestroy\0" => fn(ze_command_list_handle_t) -> ze_result_t;
    ze_command_list_close: b"zeCommandListClose\0" => fn(ze_command_list_handle_t) -> ze_result_t;
    ze_command_list_reset: b"zeCommandListReset\0" => fn(ze_command_list_handle_t) -> ze_result_t;
    ze_command_list_host_synchronize: b"zeCommandListHostSynchronize\0" => fn(ze_command_list_handle_t, u64) -> ze_result_t;
    ze_command_list_append_barrier: b"zeCommandListAppendBarrier\0" => fn(ze_command_list_handle_t, ze_event_handle_t, u32, *mut ze_event_handle_t) -> ze_result_t;
    ze_command_list_append_launch_kernel: b"zeCommandListAppendLaunchKernel\0" => fn(ze_command_list_handle_t, ze_kernel_handle_t, *const ze_group_count_t, ze_event_handle_t, u32, *mut ze_event_handle_t) -> ze_result_t;
    ze_command_list_append_memory_copy: b"zeCommandListAppendMemoryCopy\0" => fn(ze_command_list_handle_t, *mut c_void, *const c_void, usize, ze_event_handle_t, u32, *mut ze_event_handle_t) -> ze_result_t;
    ze_command_list_append_memory_fill: b"zeCommandListAppendMemoryFill\0" => fn(ze_command_list_handle_t, *mut c_void, *const c_void, usize, usize, ze_event_handle_t, u32, *mut ze_event_handle_t) -> ze_result_t;
    ze_event_pool_create: b"zeEventPoolCreate\0" => fn(ze_context_handle_t, *const ze_event_pool_desc_t, u32, *mut ze_device_handle_t, *mut ze_event_pool_handle_t) -> ze_result_t;
    ze_event_pool_destroy: b"zeEventPoolDestroy\0" => fn(ze_event_pool_handle_t) -> ze_result_t;
    ze_event_create: b"zeEventCreate\0" => fn(ze_event_pool_handle_t, *const ze_event_desc_t, *mut ze_event_handle_t) -> ze_result_t;
    ze_event_destroy: b"zeEventDestroy\0" => fn(ze_event_handle_t) -> ze_result_t;
    ze_event_query_status: b"zeEventQueryStatus\0" => fn(ze_event_handle_t) -> ze_result_t;
    ze_event_host_synchronize: b"zeEventHostSynchronize\0" => fn(ze_event_handle_t, u64) -> ze_result_t;
    ze_event_host_reset: b"zeEventHostReset\0" => fn(ze_event_handle_t) -> ze_result_t;
    ze_event_query_kernel_timestamp: b"zeEventQueryKernelTimestamp\0" => fn(ze_event_handle_t, *mut ze_kernel_timestamp_result_t) -> ze_result_t;
}

// SAFETY: Level Zero C API function pointers are stateless and thread-safe to transfer across threads.
unsafe impl Send for ZeLib {}
// SAFETY: Level Zero C API function pointers are immutable and thread-safe to invoke concurrently.
unsafe impl Sync for ZeLib {}

/// # Safety
/// Caller must ensure `T` is the exact C ABI function pointer type exported for `name` in `lib`.
unsafe fn load_sym<T: Copy>(lib: &Library, path: &str, name: &[u8]) -> L0Result<T> {
    // SAFETY: Caller guarantees `T` matches the exported C ABI symbol signature.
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
    pub(crate) fn load_default() -> L0Result<Self> {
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
    pub(crate) fn load_from(path: &str) -> L0Result<Self> {
        // SAFETY: Loading the system Level Zero loader shared library.
        let lib = unsafe { Library::new(path) }.map_err(|e| L0Error::LibraryLoad {
            path: path.to_owned(),
            message: e.to_string(),
        })?;
        Self::load_table(lib, path)
    }

    /// Resolve an optional C ABI function pointer directly from the loaded `libze_loader` DSO.
    ///
    /// # Safety
    /// Caller must ensure `T` is the exact C ABI `unsafe extern "C" fn(...)` type exported for `name`.
    pub(crate) unsafe fn try_load_sym<T: Copy>(&self, name: &[u8]) -> Option<T> {
        // SAFETY: Caller guarantees `T` matches the exported C ABI symbol signature and `self._lib`
        // remains loaded for the lifetime of `ZeLib`.
        unsafe { self._lib.get::<T>(name).ok().map(|sym| *sym) }
    }
}
