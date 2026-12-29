//! Direct Linux `xe.ko` DRM UAPI structs, ioctl numbers, and syscall wrappers.
#![allow(
    dead_code,
    reason = "Linux drm/xe_drm.h UAPI bindings mirror kernel header definitions"
)]

//! Pure-Rust Linux 7.0 `xe.ko` DRM UAPI definitions and thin syscall wrappers.
//!
//! All struct layouts, alignments, field offsets, and ioctl numbers match
//! `/usr/include/drm/xe_drm.h` and `/usr/include/drm/drm.h` on x86_64 Linux with
//! zero C header or `bindgen` build dependency, verified by compile-time assertions.

use std::ffi::{c_int, c_ulong, c_void};
use std::io;
use std::mem::{align_of, offset_of, size_of};
use std::os::fd::RawFd;
use std::ptr::NonNull;

/// Linux `_IOC` bitfield encoding (`<asm-generic/ioctl.h>`).
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

/// DRM ioctl type character (`'d'` = `0x64`).
pub(crate) const DRM_IOCTL_BASE: u8 = b'd';
/// Start of driver-private DRM ioctl numbers (`0x40`).
pub(crate) const DRM_COMMAND_BASE: u8 = 0x40;

/// Compute a Linux `_IOC(dir, type, nr, size)` ioctl request code.
#[must_use]
pub(crate) const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> c_ulong {
    (((dir as u64) << 30) | ((size as u64) << 16) | ((ty as u64) << 8) | (nr as u64)) as c_ulong
}

/// Compute a Linux `_IOW('d', nr, T)` DRM ioctl request code.
#[must_use]
pub(crate) const fn drm_iow<T>(nr: u8) -> c_ulong {
    ioc(IOC_WRITE, DRM_IOCTL_BASE, nr, size_of::<T>())
}

/// Compute a Linux `_IOWR('d', nr, T)` DRM ioctl request code.
#[must_use]
pub(crate) const fn drm_iowr<T>(nr: u8) -> c_ulong {
    ioc(IOC_READ | IOC_WRITE, DRM_IOCTL_BASE, nr, size_of::<T>())
}

/// `DRM_XE_*` driver-private ioctl offsets relative to [`DRM_COMMAND_BASE`].
pub(crate) const DRM_XE_DEVICE_QUERY: u8 = 0x00;
/// `DRM_XE_GEM_CREATE` ioctl offset.
pub(crate) const DRM_XE_GEM_CREATE: u8 = 0x01;
/// `DRM_XE_GEM_MMAP_OFFSET` ioctl offset.
pub(crate) const DRM_XE_GEM_MMAP_OFFSET: u8 = 0x02;
/// `DRM_XE_VM_CREATE` ioctl offset.
pub(crate) const DRM_XE_VM_CREATE: u8 = 0x03;
/// `DRM_XE_VM_DESTROY` ioctl offset.
pub(crate) const DRM_XE_VM_DESTROY: u8 = 0x04;
/// `DRM_XE_VM_BIND` ioctl offset.
pub(crate) const DRM_XE_VM_BIND: u8 = 0x05;
/// `DRM_XE_EXEC_QUEUE_CREATE` ioctl offset.
pub(crate) const DRM_XE_EXEC_QUEUE_CREATE: u8 = 0x06;
/// `DRM_XE_EXEC_QUEUE_DESTROY` ioctl offset.
pub(crate) const DRM_XE_EXEC_QUEUE_DESTROY: u8 = 0x07;
/// `DRM_XE_EXEC_QUEUE_GET_PROPERTY` ioctl offset.
pub(crate) const DRM_XE_EXEC_QUEUE_GET_PROPERTY: u8 = 0x08;
/// `DRM_XE_EXEC` ioctl offset.
pub(crate) const DRM_XE_EXEC: u8 = 0x09;
/// `DRM_XE_WAIT_USER_FENCE` ioctl offset.
pub(crate) const DRM_XE_WAIT_USER_FENCE: u8 = 0x0a;

/// `DRM_IOCTL_GEM_CLOSE` (`0x40086409`).
pub(crate) const DRM_IOCTL_GEM_CLOSE: c_ulong = drm_iow::<DrmGemClose>(0x09);
/// `DRM_IOCTL_XE_DEVICE_QUERY` (`0xc0286440`).
pub(crate) const DRM_IOCTL_XE_DEVICE_QUERY: c_ulong =
    drm_iowr::<DrmXeDeviceQuery>(DRM_COMMAND_BASE + DRM_XE_DEVICE_QUERY);
/// `DRM_IOCTL_XE_GEM_CREATE` (`0xc0386441`).
pub(crate) const DRM_IOCTL_XE_GEM_CREATE: c_ulong =
    drm_iowr::<DrmXeGemCreate>(DRM_COMMAND_BASE + DRM_XE_GEM_CREATE);
/// `DRM_IOCTL_XE_GEM_MMAP_OFFSET` (`0xc0286442`).
pub(crate) const DRM_IOCTL_XE_GEM_MMAP_OFFSET: c_ulong =
    drm_iowr::<DrmXeGemMmapOffset>(DRM_COMMAND_BASE + DRM_XE_GEM_MMAP_OFFSET);
/// `DRM_IOCTL_XE_VM_CREATE` (`0xc0206443`).
pub(crate) const DRM_IOCTL_XE_VM_CREATE: c_ulong =
    drm_iowr::<DrmXeVmCreate>(DRM_COMMAND_BASE + DRM_XE_VM_CREATE);
/// `DRM_IOCTL_XE_VM_DESTROY` (`0x40186444`).
pub(crate) const DRM_IOCTL_XE_VM_DESTROY: c_ulong =
    drm_iow::<DrmXeVmDestroy>(DRM_COMMAND_BASE + DRM_XE_VM_DESTROY);
/// `DRM_IOCTL_XE_VM_BIND` (`0x40886445`).
pub(crate) const DRM_IOCTL_XE_VM_BIND: c_ulong =
    drm_iow::<DrmXeVmBind>(DRM_COMMAND_BASE + DRM_XE_VM_BIND);
/// `DRM_IOCTL_XE_EXEC_QUEUE_CREATE` (`0xc0306446`).
pub(crate) const DRM_IOCTL_XE_EXEC_QUEUE_CREATE: c_ulong =
    drm_iowr::<DrmXeExecQueueCreate>(DRM_COMMAND_BASE + DRM_XE_EXEC_QUEUE_CREATE);
/// `DRM_IOCTL_XE_EXEC_QUEUE_DESTROY` (`0x40186447`).
pub(crate) const DRM_IOCTL_XE_EXEC_QUEUE_DESTROY: c_ulong =
    drm_iow::<DrmXeExecQueueDestroy>(DRM_COMMAND_BASE + DRM_XE_EXEC_QUEUE_DESTROY);
/// `DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY` (`0xc0286448`).
pub(crate) const DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY: c_ulong =
    drm_iowr::<DrmXeExecQueueGetProperty>(DRM_COMMAND_BASE + DRM_XE_EXEC_QUEUE_GET_PROPERTY);
/// `DRM_IOCTL_XE_EXEC` (`0x40386449`).
pub(crate) const DRM_IOCTL_XE_EXEC: c_ulong = drm_iow::<DrmXeExec>(DRM_COMMAND_BASE + DRM_XE_EXEC);
/// `DRM_IOCTL_XE_WAIT_USER_FENCE` (`0xc048644a`).
pub(crate) const DRM_IOCTL_XE_WAIT_USER_FENCE: c_ulong =
    drm_iowr::<DrmXeWaitUserFence>(DRM_COMMAND_BASE + DRM_XE_WAIT_USER_FENCE);

// --- Engine classes ---
/// Render engine class (`RCS`).
pub(crate) const DRM_XE_ENGINE_CLASS_RENDER: u16 = 0;
/// Copy / Blitter engine class (`BCS`).
pub(crate) const DRM_XE_ENGINE_CLASS_COPY: u16 = 1;
/// Video decode engine class (`VCS`).
pub(crate) const DRM_XE_ENGINE_CLASS_VIDEO_DECODE: u16 = 2;
/// Video enhance engine class (`VECS`).
pub(crate) const DRM_XE_ENGINE_CLASS_VIDEO_ENHANCE: u16 = 3;
/// Compute command streamer class (`CCS`).
pub(crate) const DRM_XE_ENGINE_CLASS_COMPUTE: u16 = 4;
/// Kernel pseudo-engine class for ordered VM bind queues.
pub(crate) const DRM_XE_ENGINE_CLASS_VM_BIND: u16 = 5;

// --- Memory region classes ---
/// System RAM memory region class.
pub(crate) const DRM_XE_MEM_REGION_CLASS_SYSMEM: u16 = 0;
/// Discrete GPU local VRAM memory region class.
pub(crate) const DRM_XE_MEM_REGION_CLASS_VRAM: u16 = 1;

// --- Device query selectors ---
/// Query hardware engines (`drm_xe_query_engines`).
pub(crate) const DRM_XE_DEVICE_QUERY_ENGINES: u32 = 0;
/// Query memory regions (`drm_xe_query_mem_regions`).
pub(crate) const DRM_XE_DEVICE_QUERY_MEM_REGIONS: u32 = 1;
/// Query device config array (`drm_xe_query_config`).
pub(crate) const DRM_XE_DEVICE_QUERY_CONFIG: u32 = 2;
/// Query GT list (`drm_xe_query_gt_list`).
pub(crate) const DRM_XE_DEVICE_QUERY_GT_LIST: u32 = 3;
/// Query raw hwconfig key-value table.
pub(crate) const DRM_XE_DEVICE_QUERY_HWCONFIG: u32 = 4;
/// Query GT topology masks (`drm_xe_query_topology_mask`).
pub(crate) const DRM_XE_DEVICE_QUERY_GT_TOPOLOGY: u32 = 5;
/// `DRM_XE_TOPO_DSS_GEOMETRY` topology mask type.
pub(crate) const DRM_XE_TOPO_DSS_GEOMETRY: u16 = 1;
/// `DRM_XE_TOPO_DSS_COMPUTE` topology mask type.
pub(crate) const DRM_XE_TOPO_DSS_COMPUTE: u16 = 2;
/// `DRM_XE_TOPO_EU_PER_DSS` topology mask type (one bit per SIMD8 EU).
pub(crate) const DRM_XE_TOPO_EU_PER_DSS: u16 = 4;
/// `DRM_XE_TOPO_SIMD16_EU_PER_DSS` topology mask type (one bit per SIMD16 EU on Xe2+).
pub(crate) const DRM_XE_TOPO_SIMD16_EU_PER_DSS: u16 = 5;

// --- Query config indices & flags ---
/// Config index 0: device ID (low 16 bits) and revision (bits 16..24).
pub(crate) const DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID: usize = 0;
/// Config index 1: device capability flags.
pub(crate) const DRM_XE_QUERY_CONFIG_FLAGS: usize = 1;
/// Config index 2: minimum device memory alignment.
pub(crate) const DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT: usize = 2;
/// Config index 3: maximum virtual address width in bits.
pub(crate) const DRM_XE_QUERY_CONFIG_VA_BITS: usize = 3;
/// Config index 4: highest available exec queue priority.
pub(crate) const DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY: usize = 4;
/// Config flag: device has discrete VRAM.
pub(crate) const DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM: u64 = 1 << 0;
/// Config flag: device supports `DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT`.
pub const DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY: u64 = 1 << 1;

// --- GT types ---
/// Main graphics/compute GT.
pub(crate) const DRM_XE_QUERY_GT_TYPE_MAIN: u16 = 0;
/// Standalone media GT.
pub(crate) const DRM_XE_QUERY_GT_TYPE_MEDIA: u16 = 1;

// --- GEM create flags & CPU caching ---
/// Defer physical backing allocation until bind or CPU fault.
pub(crate) const DRM_XE_GEM_CREATE_FLAG_DEFER_BACKING: u32 = 1 << 0;
/// Buffer is intended for display scanout.
pub(crate) const DRM_XE_GEM_CREATE_FLAG_SCANOUT: u32 = 1 << 1;
/// Force VRAM placement into the CPU-visible BAR portion.
pub(crate) const DRM_XE_GEM_CREATE_FLAG_NEEDS_VISIBLE_VRAM: u32 = 1 << 2;
/// Write-back CPU caching (required for SYSMEM BOs, disallowed for VRAM).
pub(crate) const DRM_XE_GEM_CPU_CACHING_WB: u16 = 1;
/// Write-combined CPU caching (required for VRAM BOs).
pub(crate) const DRM_XE_GEM_CPU_CACHING_WC: u16 = 2;

// --- GEM mmap offset flags ---
/// Query special 4 KiB PCI barrier mmap offset.
pub(crate) const DRM_XE_MMAP_OFFSET_FLAG_PCI_BARRIER: u32 = 1 << 0;

// --- VM create flags ---
/// Map unbound VAs to a scratch page.
pub(crate) const DRM_XE_VM_CREATE_FLAG_SCRATCH_PAGE: u32 = 1 << 0;
/// Long-running compute VM mode (no job timeout; sync via user fences).
pub(crate) const DRM_XE_VM_CREATE_FLAG_LR_MODE: u32 = 1 << 1;
/// Enable recoverable page faults (requires `LR_MODE`).
pub(crate) const DRM_XE_VM_CREATE_FLAG_FAULT_MODE: u32 = 1 << 2;

// --- VM bind ops & flags ---
/// Map a GEM BO into the VM.
pub(crate) const DRM_XE_VM_BIND_OP_MAP: u32 = 0x0;
/// Unmap a VA range from the VM.
pub(crate) const DRM_XE_VM_BIND_OP_UNMAP: u32 = 0x1;
/// Map a host user pointer range into the VM.
pub(crate) const DRM_XE_VM_BIND_OP_MAP_USERPTR: u32 = 0x2;
/// Unmap all bindings for a GEM BO.
pub(crate) const DRM_XE_VM_BIND_OP_UNMAP_ALL: u32 = 0x3;
/// Prefetch a mapped range into a target memory region.
pub(crate) const DRM_XE_VM_BIND_OP_PREFETCH: u32 = 0x4;

/// Map pages read-only in the GPU page tables.
pub(crate) const DRM_XE_VM_BIND_FLAG_READONLY: u32 = 1 << 0;
/// Perform page table binding immediately.
pub(crate) const DRM_XE_VM_BIND_FLAG_IMMEDIATE: u32 = 1 << 1;
/// Bind sparse NULL PTEs.
pub(crate) const DRM_XE_VM_BIND_FLAG_NULL: u32 = 1 << 2;
/// Mark VMA dumpable in error state captures.
pub(crate) const DRM_XE_VM_BIND_FLAG_DUMPABLE: u32 = 1 << 3;

// --- DG2 / Alchemist PAT indices (`drivers/gpu/drm/xe/xe_pat.c` `tgl_pat_table`) ---
/// DG2 PAT index 0: Write-Back (L3/LLC cached, `COH_AT_LEAST_1WAY` — valid for VRAM, SYSMEM WB, USERPTR).
pub const DG2_PAT_INDEX_WB: u16 = 0;
/// DG2 PAT index 1: Write-Combined (`COH_NONE`).
pub const DG2_PAT_INDEX_WC: u16 = 1;
/// DG2 PAT index 2: Write-Through (`COH_NONE`).
pub(crate) const DG2_PAT_INDEX_WT: u16 = 2;
/// DG2 PAT index 3: Uncached (`COH_NONE`).
pub const DG2_PAT_INDEX_UC: u16 = 3;

// --- DG2 / Alchemist MOCS indices (`drivers/gpu/drm/xe/xe_mocs.c` `dg2_mocs_desc`) ---
/// DG2 MOCS index 0: Uncached Coherent, Global Observation L3 (`L3_1_UC | L3_LKUP(1)`).
pub(crate) const DG2_MOCS_UC_COH_L3: u32 = 0;
/// DG2 MOCS index 1: Uncached Coherent, Global Observation Memory (`L3_1_UC | L3_GLBGO(1) | L3_LKUP(1)`).
pub(crate) const DG2_MOCS_UC: u32 = 1;
/// DG2 MOCS index 2: Uncached Non-Coherent, Global Observation Memory (`L3_1_UC | L3_GLBGO(1)`, pure L3 bypass).
pub(crate) const DG2_MOCS_UC_NON_COH: u32 = 2;
/// DG2 MOCS index 3: Write-Back L3 Cached (`L3_3_WB | L3_LKUP(1)`).
pub(crate) const DG2_MOCS_WB: u32 = 3;

// --- Xe2 / Battlemage PAT indices (`drivers/gpu/drm/xe/xe_pat.c` `xe2_pat_table` + `xe->pat.idx[]`) ---
// Xe2 PAT entries carry no GPU write-combine type; CPU caching is chosen at `GEM_CREATE` instead.
/// Xe2 PAT index 0: L3 WB, L4 UC, `COH_NONE` (Mesa `writecombining` GPU side).
pub(crate) const XE2_PAT_INDEX_WC: u16 = 0;
/// Xe2 PAT index 2 (`XE_CACHE_WB`): L3 WB, L4 UC, 2-way coherent (valid for VRAM, SYSMEM WB, USERPTR).
pub(crate) const XE2_PAT_INDEX_WB: u16 = 2;
/// Xe2 PAT index 3 (`XE_CACHE_NONE`): L3 UC, L4 UC, `COH_NONE`, uncompressed.
pub(crate) const XE2_PAT_INDEX_UC: u16 = 3;
/// Xe2 PAT index 15 (`XE_CACHE_WT`): no-promote, **compressed**, L3 XD, L4 WT (display-only; never compute).
pub(crate) const XE2_PAT_INDEX_WT: u16 = 15;

// --- Xe2 / Battlemage MOCS indices (`drivers/gpu/drm/xe/xe_mocs.c` `xe2_mocs_table`) ---
/// Xe2 MOCS index 0: defers to the per-page PAT (every other Xe2 entry sets `IG_PAT`).
pub(crate) const XE2_MOCS_DEFER_TO_PAT: u32 = 0;
/// Xe2 MOCS index 3 (`uc_index`): L3 UC + L4 UC, overrides PAT.
pub(crate) const XE2_MOCS_UC: u32 = 3;
/// Xe2 MOCS index 4 (`wb_index`): L3 WB + L4 WB, overrides PAT.
pub(crate) const XE2_MOCS_WB: u32 = 4;

// --- Exec queue flags & properties ---
/// Low-latency scheduling hint for exec queue creation.
pub const DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT: u32 = 1 << 0;
/// Exec queue `GET_PROPERTY` selector: non-zero if queue was banned due to hang/error.
pub(crate) const DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN: u32 = 0;

// --- Sync types & flags ---
/// Binary DRM syncobj.
pub(crate) const DRM_XE_SYNC_TYPE_SYNCOBJ: u32 = 0x0;
/// Timeline DRM syncobj.
pub(crate) const DRM_XE_SYNC_TYPE_TIMELINE_SYNCOBJ: u32 = 0x1;
/// Memory-based user fence (CPU pointer for `VM_BIND`, GPU VA for `EXEC`).
pub(crate) const DRM_XE_SYNC_TYPE_USER_FENCE: u32 = 0x2;
/// Signal this sync upon operation completion (if unset, wait on it).
pub(crate) const DRM_XE_SYNC_FLAG_SIGNAL: u32 = 1 << 0;

// --- Wait user fence ops & flags ---
/// Wait until `(*addr & mask) == (value & mask)`.
pub(crate) const DRM_XE_UFENCE_WAIT_OP_EQ: u16 = 0x0;
/// Wait until `(*addr & mask) != (value & mask)`.
pub(crate) const DRM_XE_UFENCE_WAIT_OP_NEQ: u16 = 0x1;
/// Wait until `(*addr & mask) > (value & mask)`.
pub(crate) const DRM_XE_UFENCE_WAIT_OP_GT: u16 = 0x2;
/// Wait until `(*addr & mask) >= (value & mask)`.
pub(crate) const DRM_XE_UFENCE_WAIT_OP_GTE: u16 = 0x3;
/// Wait until `(*addr & mask) < (value & mask)`.
pub(crate) const DRM_XE_UFENCE_WAIT_OP_LT: u16 = 0x4;
/// Wait until `(*addr & mask) <= (value & mask)`.
pub(crate) const DRM_XE_UFENCE_WAIT_OP_LTE: u16 = 0x5;
/// Interpret `timeout` as an absolute `CLOCK_MONOTONIC` deadline in ns.
pub(crate) const DRM_XE_UFENCE_WAIT_FLAG_ABSTIME: u16 = 1 << 0;

/// Linux `ETIME` (`62`) returned by `DRM_IOCTL_XE_WAIT_USER_FENCE` on timeout.
pub(crate) const LINUX_ETIME: i32 = 62;

/// `mmap` protection flag: readable pages (`PROT_READ`).
pub(crate) const PROT_READ: c_int = 1;
/// `mmap` protection flag: writable pages (`PROT_WRITE`).
pub(crate) const PROT_WRITE: c_int = 2;
/// `mmap` mapping flag: shared mapping (`MAP_SHARED`).
pub(crate) const MAP_SHARED: c_int = 1;

/// `struct drm_gem_close` (`<drm/drm.h>`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmGemClose {
    /// GEM object handle to close.
    pub(crate) handle: u32,
    /// Must be zero.
    pub(crate) pad: u32,
}

/// `struct drm_xe_user_extension`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeUserExtension {
    /// Pointer to the next extension struct, or `0`.
    pub(crate) next_extension: u64,
    /// Extension identifier scoped to the owning ioctl.
    pub(crate) name: u32,
    /// Must be zero.
    pub(crate) pad: u32,
}

/// `struct drm_xe_ext_set_property`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeExtSetProperty {
    /// Base extension chain header.
    pub(crate) base: DrmXeUserExtension,
    /// Property selector.
    pub(crate) property: u32,
    /// Must be zero.
    pub(crate) pad: u32,
    /// Inline property value or user pointer.
    pub(crate) value_or_ptr: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_engine_class_instance`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmXeEngineClassInstance {
    /// Engine class (`DRM_XE_ENGINE_CLASS_*`).
    pub(crate) engine_class: u16,
    /// Engine instance index within its class.
    pub(crate) engine_instance: u16,
    /// GT identifier owning this engine.
    pub(crate) gt_id: u16,
    /// Must be zero.
    pub(crate) pad: u16,
}

/// `struct drm_xe_engine`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeEngine {
    /// Engine class/instance/GT tuple.
    pub(crate) instance: DrmXeEngineClassInstance,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 3],
}

/// Fixed header of `struct drm_xe_query_engines` followed by `num_engines` [`DrmXeEngine`] items.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeQueryEnginesHeader {
    /// Number of [`DrmXeEngine`] elements following this header.
    pub(crate) num_engines: u32,
    /// Must be zero.
    pub(crate) pad: u32,
}

/// `struct drm_xe_mem_region`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmXeMemRegion {
    /// Memory class (`DRM_XE_MEM_REGION_CLASS_SYSMEM` or `VRAM`).
    pub(crate) mem_class: u16,
    /// Unique placement bit index for `drm_xe_gem_create.placement`.
    pub(crate) instance: u16,
    /// Minimum page size and VA/size alignment in bytes.
    pub(crate) min_page_size: u32,
    /// Usable region capacity in bytes.
    pub(crate) total_size: u64,
    /// Estimated used bytes (requires elevated caps; otherwise `0`).
    pub(crate) used: u64,
    /// CPU-accessible BAR portion in bytes (VRAM only).
    pub(crate) cpu_visible_size: u64,
    /// Estimated used CPU-visible bytes (VRAM only).
    pub(crate) cpu_visible_used: u64,
    /// Reserved.
    pub(crate) reserved: [u64; 6],
}

/// Fixed header of `struct drm_xe_query_mem_regions`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeQueryMemRegionsHeader {
    /// Number of [`DrmXeMemRegion`] elements following this header.
    pub(crate) num_mem_regions: u32,
    /// Must be zero.
    pub(crate) pad: u32,
}

/// Fixed header of `struct drm_xe_query_config`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeQueryConfigHeader {
    /// Number of `u64` entries following this header.
    pub(crate) num_params: u32,
    /// Must be zero.
    pub(crate) pad: u32,
}

/// `struct drm_xe_gt`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeGt {
    /// GT type (`DRM_XE_QUERY_GT_TYPE_MAIN` or `MEDIA`).
    pub(crate) gt_type: u16,
    /// Tile identifier.
    pub(crate) tile_id: u16,
    /// Unique GT identifier within the PCI device.
    pub(crate) gt_id: u16,
    /// Padding (MBZ).
    pub(crate) pad: [u16; 3],
    /// Timestamp reference clock frequency in Hz.
    pub(crate) reference_clock: u32,
    /// Placement bitmask of memory regions near this GT.
    pub(crate) near_mem_regions: u64,
    /// Placement bitmask of memory regions far from this GT.
    pub(crate) far_mem_regions: u64,
    /// Graphics/media IP major version (GMD_ID platforms).
    pub(crate) ip_ver_major: u16,
    /// Graphics/media IP minor version.
    pub(crate) ip_ver_minor: u16,
    /// Graphics/media IP revision.
    pub(crate) ip_ver_rev: u16,
    /// Padding (MBZ).
    pub(crate) pad2: u16,
    /// Reserved.
    pub(crate) reserved: [u64; 7],
}

/// Fixed header of `struct drm_xe_query_gt_list`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeQueryGtListHeader {
    /// Number of [`DrmXeGt`] elements following this header.
    pub(crate) num_gt: u32,
    /// Must be zero.
    pub(crate) pad: u32,
}

/// Fixed header of `struct drm_xe_query_topology_mask`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeQueryTopologyMaskHeader {
    /// GT identifier owning this mask.
    pub(crate) gt_id: u16,
    /// Topology mask type (`DRM_XE_TOPO_*`).
    pub(crate) topo_type: u16,
    /// Number of mask bytes following this header.
    pub(crate) num_bytes: u32,
}

/// `struct drm_xe_device_query`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeDeviceQuery {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Query selector (`DRM_XE_DEVICE_QUERY_*`).
    pub(crate) query: u32,
    /// Size in bytes (pass `0` on first ioctl to query required size).
    pub(crate) size: u32,
    /// User pointer to output buffer (`0` on size-probe call).
    pub(crate) data: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_gem_create`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeGemCreate {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Size in bytes (aligned to placement region `min_page_size`).
    pub(crate) size: u64,
    /// Bitmask of allowed [`DrmXeMemRegion::instance`] placements.
    pub(crate) placement: u32,
    /// `DRM_XE_GEM_CREATE_FLAG_*` mask.
    pub(crate) flags: u32,
    /// Optional exclusive VM ID (`0` for shareable BO).
    pub(crate) vm_id: u32,
    /// Returned non-zero GEM handle.
    pub(crate) handle: u32,
    /// `DRM_XE_GEM_CPU_CACHING_WB` or `DRM_XE_GEM_CPU_CACHING_WC`.
    pub(crate) cpu_caching: u16,
    /// Padding (MBZ).
    pub(crate) pad: [u16; 3],
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_gem_mmap_offset`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeGemMmapOffset {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// GEM handle to map (`0` when `DRM_XE_MMAP_OFFSET_FLAG_PCI_BARRIER` is set).
    pub(crate) handle: u32,
    /// `DRM_XE_MMAP_OFFSET_FLAG_*`.
    pub(crate) flags: u32,
    /// Returned fake file offset to pass to `mmap(2)`.
    pub(crate) offset: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_vm_create`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeVmCreate {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// `DRM_XE_VM_CREATE_FLAG_*` bitmask.
    pub(crate) flags: u32,
    /// Returned VM identifier.
    pub(crate) vm_id: u32,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_vm_destroy`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeVmDestroy {
    /// VM identifier to destroy.
    pub(crate) vm_id: u32,
    /// Must be zero.
    pub(crate) pad: u32,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_vm_bind_op`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeVmBindOp {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// GEM handle for `MAP` (`0` for `MAP_USERPTR` and `UNMAP`).
    pub(crate) obj: u32,
    /// Platform PAT index (`DG2_PAT_INDEX_*`).
    pub(crate) pat_index: u16,
    /// Must be zero.
    pub(crate) pad: u16,
    /// `obj_offset` for `MAP`, host `userptr` for `MAP_USERPTR`, or mirror offset.
    pub(crate) obj_offset_or_userptr: u64,
    /// Number of bytes to map or unmap (`0` for `UNMAP_ALL`).
    pub(crate) range: u64,
    /// Target GPU virtual address (`0` for `UNMAP_ALL`).
    pub(crate) addr: u64,
    /// `DRM_XE_VM_BIND_OP_*` operation code.
    pub(crate) op: u32,
    /// `DRM_XE_VM_BIND_FLAG_*` bitmask.
    pub(crate) flags: u32,
    /// Target memory region instance (only for `PREFETCH`).
    pub(crate) prefetch_mem_region_instance: u32,
    /// Must be zero.
    pub(crate) pad2: u32,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 3],
}

impl DrmXeVmBindOp {
    /// Construct a `MAP` op binding a GEM BO at `gpu_va`.
    #[must_use]
    pub(crate) const fn map_bo(
        handle: u32,
        obj_offset: u64,
        gpu_va: u64,
        range: u64,
        pat_index: u16,
    ) -> Self {
        Self {
            extensions: 0,
            obj: handle,
            pat_index,
            pad: 0,
            obj_offset_or_userptr: obj_offset,
            range,
            addr: gpu_va,
            op: DRM_XE_VM_BIND_OP_MAP,
            flags: 0,
            prefetch_mem_region_instance: 0,
            pad2: 0,
            reserved: [0; 3],
        }
    }

    /// Construct a `MAP_USERPTR` op binding a page-aligned host address at `gpu_va`.
    #[must_use]
    pub(crate) const fn map_userptr(
        userptr: u64,
        gpu_va: u64,
        range: u64,
        pat_index: u16,
        flags: u32,
    ) -> Self {
        Self {
            extensions: 0,
            obj: 0,
            pat_index,
            pad: 0,
            obj_offset_or_userptr: userptr,
            range,
            addr: gpu_va,
            op: DRM_XE_VM_BIND_OP_MAP_USERPTR,
            flags,
            prefetch_mem_region_instance: 0,
            pad2: 0,
            reserved: [0; 3],
        }
    }

    /// Construct an `UNMAP` op unbinding `[gpu_va, gpu_va + range)`.
    #[must_use]
    pub(crate) const fn unmap(gpu_va: u64, range: u64) -> Self {
        Self {
            extensions: 0,
            obj: 0,
            pat_index: 0,
            pad: 0,
            obj_offset_or_userptr: 0,
            range,
            addr: gpu_va,
            op: DRM_XE_VM_BIND_OP_UNMAP,
            flags: 0,
            prefetch_mem_region_instance: 0,
            pad2: 0,
            reserved: [0; 3],
        }
    }
}

/// Union payload of `struct drm_xe_vm_bind` (`bind` when `num_binds == 1`, else `vector_of_binds`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union DrmXeVmBindOpOrVec {
    /// Inline bind op used when `num_binds == 1`.
    pub(crate) bind: DrmXeVmBindOp,
    /// User pointer to array of [`DrmXeVmBindOp`] when `num_binds > 1`.
    pub(crate) vector_of_binds: u64,
}

impl Default for DrmXeVmBindOpOrVec {
    fn default() -> Self {
        Self {
            bind: DrmXeVmBindOp::default(),
        }
    }
}

/// `struct drm_xe_vm_bind`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DrmXeVmBind {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Target VM ID.
    pub(crate) vm_id: u32,
    /// VM bind exec queue ID (`0` selects the default bind queue).
    pub(crate) exec_queue_id: u32,
    /// Must be zero.
    pub(crate) pad: u32,
    /// Number of bind operations (`1` uses inline `op.bind`).
    pub(crate) num_binds: u32,
    /// Inline single op or pointer to op vector.
    pub(crate) op: DrmXeVmBindOpOrVec,
    /// Must be zero.
    pub(crate) pad2: u32,
    /// Number of [`DrmXeSync`] entries at `syncs`.
    pub(crate) num_syncs: u32,
    /// User pointer to [`DrmXeSync`] array.
    pub(crate) syncs: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

impl DrmXeVmBind {
    /// Build a single-operation `VM_BIND` request.
    #[must_use]
    pub(crate) const fn single(
        vm_id: u32,
        exec_queue_id: u32,
        bind: DrmXeVmBindOp,
        syncs_ptr: u64,
        num_syncs: u32,
    ) -> Self {
        Self {
            extensions: 0,
            vm_id,
            exec_queue_id,
            pad: 0,
            num_binds: 1,
            op: DrmXeVmBindOpOrVec { bind },
            pad2: 0,
            num_syncs,
            syncs: syncs_ptr,
            reserved: [0; 2],
        }
    }

    /// Build a multi-operation `VM_BIND` request pointing to a slice of [`DrmXeVmBindOp`].
    #[must_use]
    pub(crate) const fn vector(
        vm_id: u32,
        exec_queue_id: u32,
        ops_ptr: u64,
        num_binds: u32,
        syncs_ptr: u64,
        num_syncs: u32,
    ) -> Self {
        Self {
            extensions: 0,
            vm_id,
            exec_queue_id,
            pad: 0,
            num_binds,
            op: DrmXeVmBindOpOrVec {
                vector_of_binds: ops_ptr,
            },
            pad2: 0,
            num_syncs,
            syncs: syncs_ptr,
            reserved: [0; 2],
        }
    }
}

/// `struct drm_xe_exec_queue_create`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeExecQueueCreate {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Submission width (batch buffers per exec; `1` for standard queues).
    pub(crate) width: u16,
    /// Number of valid engine placements.
    pub(crate) num_placements: u16,
    /// Owning VM ID.
    pub(crate) vm_id: u32,
    /// Queue creation flags (`DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT`).
    pub(crate) flags: u32,
    /// Returned exec queue ID.
    pub(crate) exec_queue_id: u32,
    /// User pointer to `width * num_placements` [`DrmXeEngineClassInstance`] array.
    pub(crate) instances: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_exec_queue_destroy`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeExecQueueDestroy {
    /// Exec queue ID to destroy.
    pub(crate) exec_queue_id: u32,
    /// Must be zero.
    pub(crate) pad: u32,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_exec_queue_get_property`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeExecQueueGetProperty {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Exec queue ID to query.
    pub(crate) exec_queue_id: u32,
    /// Property selector (`DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN`).
    pub(crate) property: u32,
    /// Returned property value.
    pub(crate) value: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_sync`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeSync {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Sync type (`DRM_XE_SYNC_TYPE_*`).
    pub(crate) sync_type: u32,
    /// Sync flags (`DRM_XE_SYNC_FLAG_SIGNAL` for out-sync).
    pub(crate) flags: u32,
    /// Syncobj handle (low 32 bits) or qword-aligned user fence address (`u64`).
    pub(crate) handle_or_addr: u64,
    /// Value written on signal or waited on for timeline/user-fence syncs.
    pub(crate) timeline_value: u64,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

impl DrmXeSync {
    /// Construct a `DRM_XE_SYNC_TYPE_USER_FENCE` out-sync (signal).
    ///
    /// For `VM_BIND`, `addr` is a CPU user pointer; for `EXEC`, `addr` is a GPU VA in the VM.
    #[must_use]
    pub(crate) const fn signal_user_fence(addr: u64, value: u64) -> Self {
        Self {
            extensions: 0,
            sync_type: DRM_XE_SYNC_TYPE_USER_FENCE,
            flags: DRM_XE_SYNC_FLAG_SIGNAL,
            handle_or_addr: addr,
            timeline_value: value,
            reserved: [0; 2],
        }
    }
}

/// `struct drm_xe_exec`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeExec {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Target exec queue ID.
    pub(crate) exec_queue_id: u32,
    /// Number of [`DrmXeSync`] entries at `syncs`.
    pub(crate) num_syncs: u32,
    /// User pointer to [`DrmXeSync`] array.
    pub(crate) syncs: u64,
    /// Batch buffer GPU VA (when `num_batch_buffer == 1`) or pointer to VA array.
    pub(crate) address: u64,
    /// Number of batch buffers (must match queue `width`).
    pub(crate) num_batch_buffer: u16,
    /// Padding (MBZ).
    pub(crate) pad: [u16; 3],
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

/// `struct drm_xe_wait_user_fence`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrmXeWaitUserFence {
    /// Pointer to extension chain, or `0`.
    pub(crate) extensions: u64,
    /// Qword-aligned CPU user pointer to wait on.
    pub(crate) addr: u64,
    /// Comparison op (`DRM_XE_UFENCE_WAIT_OP_*`).
    pub(crate) op: u16,
    /// Wait flags (`0` for relative timeout, `DRM_XE_UFENCE_WAIT_FLAG_ABSTIME` for absolute).
    pub(crate) flags: u16,
    /// Must be zero.
    pub(crate) pad: u32,
    /// Target comparison value.
    pub(crate) value: u64,
    /// Bitmask applied before comparison.
    pub(crate) mask: u64,
    /// Timeout in nanoseconds (updated in-place on `EINTR` for relative waits).
    pub(crate) timeout: i64,
    /// Exec queue ID associated with the fence (`0` for VM bind waits).
    pub(crate) exec_queue_id: u32,
    /// Must be zero.
    pub(crate) pad2: u32,
    /// Reserved (must be zero).
    pub(crate) reserved: [u64; 2],
}

extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

/// Invoke `ioctl(fd, request, arg)` and retry automatically on `EINTR`.
///
/// # Safety
/// The caller must ensure `fd` is a valid open DRM render-node descriptor and
/// `arg` matches the exact kernel ABI type expected by `request`.
pub(crate) unsafe fn ioctl_retry<T>(fd: RawFd, request: c_ulong, arg: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: Caller guarantees `fd` is open and `arg` matches `request`'s kernel ABI layout.
        let rc = unsafe { ioctl(fd, request, std::ptr::from_mut(arg).cast::<c_void>()) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Map `length` bytes of a GEM buffer object at fake `offset` with `PROT_READ | PROT_WRITE`.
pub(crate) fn mmap_bo(fd: RawFd, length: usize, offset: u64) -> io::Result<NonNull<u8>> {
    let off = i64::try_from(offset)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "mmap offset exceeds i64::MAX"))?;
    // SAFETY: `fd` is an open DRM render node and `offset` was returned by `DRM_IOCTL_XE_GEM_MMAP_OFFSET`.
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            length,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            off,
        )
    };
    if ptr as isize == -1 {
        return Err(io::Error::last_os_error());
    }
    NonNull::new(ptr.cast::<u8>())
        .ok_or_else(|| io::Error::other("mmap returned null without MAP_FAILED"))
}

/// Unmap a previous [`mmap_bo`] mapping.
///
/// # Safety
/// `ptr` and `length` must match an active mapping returned by [`mmap_bo`] that
/// is no longer aliased by any Rust reference.
pub(crate) unsafe fn munmap_bo(ptr: NonNull<u8>, length: usize) -> io::Result<()> {
    // SAFETY: Caller guarantees `(ptr, length)` is a live mapping with no active references.
    let rc = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), length) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

// Compile-time ABI verification against Linux 7.0 `/usr/include/drm/xe_drm.h` & `drm.h` (x86_64).
const _: () = {
    // Verified ioctl numbers.
    assert!(DRM_IOCTL_GEM_CLOSE == 0x4008_6409);
    assert!(DRM_IOCTL_XE_DEVICE_QUERY == 0xc028_6440);
    assert!(DRM_IOCTL_XE_GEM_CREATE == 0xc038_6441);
    assert!(DRM_IOCTL_XE_GEM_MMAP_OFFSET == 0xc028_6442);
    assert!(DRM_IOCTL_XE_VM_CREATE == 0xc020_6443);
    assert!(DRM_IOCTL_XE_VM_DESTROY == 0x4018_6444);
    assert!(DRM_IOCTL_XE_VM_BIND == 0x4088_6445);
    assert!(DRM_IOCTL_XE_EXEC_QUEUE_CREATE == 0xc030_6446);
    assert!(DRM_IOCTL_XE_EXEC_QUEUE_DESTROY == 0x4018_6447);
    assert!(DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY == 0xc028_6448);
    assert!(DRM_IOCTL_XE_EXEC == 0x4038_6449);
    assert!(DRM_IOCTL_XE_WAIT_USER_FENCE == 0xc048_644a);

    // Verified struct sizes & alignments.
    assert!(size_of::<DrmGemClose>() == 8 && align_of::<DrmGemClose>() == 4);
    assert!(size_of::<DrmXeUserExtension>() == 16 && align_of::<DrmXeUserExtension>() == 8);
    assert!(size_of::<DrmXeExtSetProperty>() == 48 && align_of::<DrmXeExtSetProperty>() == 8);
    assert!(
        size_of::<DrmXeEngineClassInstance>() == 8 && align_of::<DrmXeEngineClassInstance>() == 2
    );
    assert!(size_of::<DrmXeEngine>() == 32 && align_of::<DrmXeEngine>() == 8);
    assert!(size_of::<DrmXeQueryEnginesHeader>() == 8);
    assert!(size_of::<DrmXeMemRegion>() == 88 && align_of::<DrmXeMemRegion>() == 8);
    assert!(size_of::<DrmXeQueryMemRegionsHeader>() == 8);
    assert!(size_of::<DrmXeQueryConfigHeader>() == 8);
    assert!(size_of::<DrmXeGt>() == 96 && align_of::<DrmXeGt>() == 8);
    assert!(size_of::<DrmXeQueryGtListHeader>() == 8);
    assert!(size_of::<DrmXeQueryTopologyMaskHeader>() == 8);
    assert!(size_of::<DrmXeDeviceQuery>() == 40 && align_of::<DrmXeDeviceQuery>() == 8);
    assert!(size_of::<DrmXeGemCreate>() == 56 && align_of::<DrmXeGemCreate>() == 8);
    assert!(size_of::<DrmXeGemMmapOffset>() == 40 && align_of::<DrmXeGemMmapOffset>() == 8);
    assert!(size_of::<DrmXeVmCreate>() == 32 && align_of::<DrmXeVmCreate>() == 8);
    assert!(size_of::<DrmXeVmDestroy>() == 24 && align_of::<DrmXeVmDestroy>() == 8);
    assert!(size_of::<DrmXeVmBindOp>() == 80 && align_of::<DrmXeVmBindOp>() == 8);
    assert!(size_of::<DrmXeVmBind>() == 136 && align_of::<DrmXeVmBind>() == 8);
    assert!(size_of::<DrmXeExecQueueCreate>() == 48 && align_of::<DrmXeExecQueueCreate>() == 8);
    assert!(size_of::<DrmXeExecQueueDestroy>() == 24 && align_of::<DrmXeExecQueueDestroy>() == 8);
    assert!(
        size_of::<DrmXeExecQueueGetProperty>() == 40
            && align_of::<DrmXeExecQueueGetProperty>() == 8
    );
    assert!(size_of::<DrmXeSync>() == 48 && align_of::<DrmXeSync>() == 8);
    assert!(size_of::<DrmXeExec>() == 56 && align_of::<DrmXeExec>() == 8);
    assert!(size_of::<DrmXeWaitUserFence>() == 72 && align_of::<DrmXeWaitUserFence>() == 8);

    // Verified critical field offsets.
    assert!(offset_of!(DrmXeDeviceQuery, query) == 8);
    assert!(offset_of!(DrmXeDeviceQuery, size) == 12);
    assert!(offset_of!(DrmXeDeviceQuery, data) == 16);
    assert!(offset_of!(DrmXeGt, reference_clock) == 12);
    assert!(offset_of!(DrmXeGt, near_mem_regions) == 16);
    assert!(offset_of!(DrmXeGt, ip_ver_major) == 32);
    assert!(offset_of!(DrmXeMemRegion, min_page_size) == 4);
    assert!(offset_of!(DrmXeMemRegion, total_size) == 8);
    assert!(offset_of!(DrmXeMemRegion, cpu_visible_size) == 24);
    assert!(offset_of!(DrmXeGemCreate, placement) == 16);
    assert!(offset_of!(DrmXeGemCreate, vm_id) == 24);
    assert!(offset_of!(DrmXeGemCreate, handle) == 28);
    assert!(offset_of!(DrmXeGemCreate, cpu_caching) == 32);
    assert!(offset_of!(DrmXeVmBindOp, pat_index) == 12);
    assert!(offset_of!(DrmXeVmBindOp, obj_offset_or_userptr) == 16);
    assert!(offset_of!(DrmXeVmBindOp, range) == 24);
    assert!(offset_of!(DrmXeVmBindOp, addr) == 32);
    assert!(offset_of!(DrmXeVmBindOp, op) == 40);
    assert!(offset_of!(DrmXeVmBindOp, prefetch_mem_region_instance) == 48);
    assert!(offset_of!(DrmXeVmBind, num_binds) == 20);
    assert!(offset_of!(DrmXeVmBind, op) == 24);
    assert!(offset_of!(DrmXeVmBind, num_syncs) == 108);
    assert!(offset_of!(DrmXeVmBind, syncs) == 112);
    assert!(offset_of!(DrmXeExecQueueCreate, vm_id) == 12);
    assert!(offset_of!(DrmXeExecQueueCreate, exec_queue_id) == 20);
    assert!(offset_of!(DrmXeExecQueueCreate, instances) == 24);
    assert!(offset_of!(DrmXeSync, handle_or_addr) == 16);
    assert!(offset_of!(DrmXeSync, timeline_value) == 24);
    assert!(offset_of!(DrmXeExec, syncs) == 16);
    assert!(offset_of!(DrmXeExec, address) == 24);
    assert!(offset_of!(DrmXeExec, num_batch_buffer) == 32);
    assert!(offset_of!(DrmXeWaitUserFence, addr) == 8);
    assert!(offset_of!(DrmXeWaitUserFence, op) == 16);
    assert!(offset_of!(DrmXeWaitUserFence, value) == 24);
    assert!(offset_of!(DrmXeWaitUserFence, timeout) == 40);
    assert!(offset_of!(DrmXeWaitUserFence, exec_queue_id) == 48);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xe_ioctl_numbers_match_linux_7_0_headers() {
        assert_eq!(DRM_IOCTL_GEM_CLOSE, 0x4008_6409);
        assert_eq!(DRM_IOCTL_XE_DEVICE_QUERY, 0xc028_6440);
        assert_eq!(DRM_IOCTL_XE_GEM_CREATE, 0xc038_6441);
        assert_eq!(DRM_IOCTL_XE_GEM_MMAP_OFFSET, 0xc028_6442);
        assert_eq!(DRM_IOCTL_XE_VM_CREATE, 0xc020_6443);
        assert_eq!(DRM_IOCTL_XE_VM_DESTROY, 0x4018_6444);
        assert_eq!(DRM_IOCTL_XE_VM_BIND, 0x4088_6445);
        assert_eq!(DRM_IOCTL_XE_EXEC_QUEUE_CREATE, 0xc030_6446);
        assert_eq!(DRM_IOCTL_XE_EXEC_QUEUE_DESTROY, 0x4018_6447);
        assert_eq!(DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY, 0xc028_6448);
        assert_eq!(DRM_IOCTL_XE_EXEC, 0x4038_6449);
        assert_eq!(DRM_IOCTL_XE_WAIT_USER_FENCE, 0xc048_644a);
    }

    #[test]
    fn vm_bind_and_sync_constructors_populate_expected_fields() {
        let map = DrmXeVmBindOp::map_bo(7, 4096, 0x10_0000_0000, 65536, DG2_PAT_INDEX_WB);
        assert_eq!(map.obj, 7);
        assert_eq!(map.obj_offset_or_userptr, 4096);
        assert_eq!(map.addr, 0x10_0000_0000);
        assert_eq!(map.range, 65536);
        assert_eq!(map.pat_index, DG2_PAT_INDEX_WB);
        assert_eq!(map.op, DRM_XE_VM_BIND_OP_MAP);

        let up = DrmXeVmBindOp::map_userptr(
            0x7fff_0000_1000,
            0x10_0020_0000,
            4096,
            DG2_PAT_INDEX_WB,
            DRM_XE_VM_BIND_FLAG_READONLY,
        );
        assert_eq!(up.obj, 0);
        assert_eq!(up.obj_offset_or_userptr, 0x7fff_0000_1000);
        assert_eq!(up.op, DRM_XE_VM_BIND_OP_MAP_USERPTR);
        assert_eq!(up.flags, DRM_XE_VM_BIND_FLAG_READONLY);

        let unmap = DrmXeVmBindOp::unmap(0x10_0000_0000, 65536);
        assert_eq!(unmap.obj, 0);
        assert_eq!(unmap.op, DRM_XE_VM_BIND_OP_UNMAP);

        let sync = DrmXeSync::signal_user_fence(0xdead_beef_0000, 42);
        assert_eq!(sync.sync_type, DRM_XE_SYNC_TYPE_USER_FENCE);
        assert_eq!(sync.flags, DRM_XE_SYNC_FLAG_SIGNAL);
        assert_eq!(sync.handle_or_addr, 0xdead_beef_0000);
        assert_eq!(sync.timeline_value, 42);

        let bind = DrmXeVmBind::single(3, 0, map, 0x1234, 1);
        assert_eq!(bind.vm_id, 3);
        assert_eq!(bind.num_binds, 1);
        assert_eq!(bind.num_syncs, 1);
        assert_eq!(bind.syncs, 0x1234);
        // SAFETY: `DrmXeVmBind::single` initialized the `bind` variant of `op`.
        let inner = unsafe { bind.op.bind };
        assert_eq!(inner, map);

        let vec_bind = DrmXeVmBind::vector(3, 0, 0x5678, 2, 0x1234, 1);
        assert_eq!(vec_bind.num_binds, 2);
        // SAFETY: `DrmXeVmBind::vector` initialized the `vector_of_binds` variant of `op`.
        let ptr = unsafe { vec_bind.op.vector_of_binds };
        assert_eq!(ptr, 0x5678);
    }
}
