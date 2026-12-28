//! Direct `xe.ko` render-node device, `DEVICE_QUERY`, LR-mode VM, exec queues,
//! and `WAIT_USER_FENCE` submission layer.

use std::fs::{File, OpenOptions};
use std::io;
use std::mem::size_of;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::error::{L0Error, L0Result};
use crate::zebin_pack::intel_gpu_arch;

use super::uapi::{
    ioctl_retry, DrmXeDeviceQuery, DrmXeEngine, DrmXeEngineClassInstance, DrmXeExec,
    DrmXeExecQueueCreate, DrmXeExecQueueDestroy, DrmXeExecQueueGetProperty, DrmXeGt,
    DrmXeMemRegion, DrmXeQueryConfigHeader, DrmXeQueryEnginesHeader, DrmXeQueryGtListHeader,
    DrmXeQueryMemRegionsHeader, DrmXeQueryTopologyMaskHeader, DrmXeSync, DrmXeVmBind,
    DrmXeVmBindOp, DrmXeVmCreate, DrmXeVmDestroy, DrmXeWaitUserFence, DG2_MOCS_UC,
    DG2_MOCS_UC_NON_COH, DG2_MOCS_WB, DG2_PAT_INDEX_UC, DG2_PAT_INDEX_WB, DG2_PAT_INDEX_WC,
    DG2_PAT_INDEX_WT, DRM_IOCTL_XE_DEVICE_QUERY, DRM_IOCTL_XE_EXEC, DRM_IOCTL_XE_EXEC_QUEUE_CREATE,
    DRM_IOCTL_XE_EXEC_QUEUE_DESTROY, DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY, DRM_IOCTL_XE_VM_BIND,
    DRM_IOCTL_XE_VM_CREATE, DRM_IOCTL_XE_VM_DESTROY, DRM_IOCTL_XE_WAIT_USER_FENCE,
    DRM_XE_DEVICE_QUERY_CONFIG, DRM_XE_DEVICE_QUERY_ENGINES, DRM_XE_DEVICE_QUERY_GT_LIST,
    DRM_XE_DEVICE_QUERY_GT_TOPOLOGY, DRM_XE_DEVICE_QUERY_HWCONFIG, DRM_XE_DEVICE_QUERY_MEM_REGIONS,
    DRM_XE_ENGINE_CLASS_COMPUTE, DRM_XE_ENGINE_CLASS_COPY, DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN,
    DRM_XE_MEM_REGION_CLASS_SYSMEM, DRM_XE_MEM_REGION_CLASS_VRAM, DRM_XE_QUERY_CONFIG_FLAGS,
    DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM, DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY,
    DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT, DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID,
    DRM_XE_QUERY_CONFIG_VA_BITS, DRM_XE_QUERY_GT_TYPE_MAIN, DRM_XE_TOPO_DSS_COMPUTE,
    DRM_XE_TOPO_DSS_GEOMETRY, DRM_XE_TOPO_EU_PER_DSS, DRM_XE_TOPO_SIMD16_EU_PER_DSS,
    DRM_XE_UFENCE_WAIT_OP_GTE, DRM_XE_VM_CREATE_FLAG_LR_MODE, LINUX_ETIME, XE2_MOCS_DEFER_TO_PAT,
    XE2_MOCS_UC, XE2_MOCS_WB, XE2_PAT_INDEX_UC, XE2_PAT_INDEX_WB, XE2_PAT_INDEX_WC,
    XE2_PAT_INDEX_WT,
};

/// Default Linux DRM render node path.
pub const DEFAULT_RENDER_NODE: &str = "/dev/dri/renderD128";
/// Default finite `WAIT_USER_FENCE` timeout (`5 s`) to prevent infinite hangs.
pub const DEFAULT_WAIT_TIMEOUT_NS: i64 = 5_000_000_000;
/// Default strict VRAM cap (`96 MiB`) protecting co-resident `xedeek.service` on Arc A770.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 96 * 1024 * 1024;
/// 4 KiB standard page alignment for host/system and `USERPTR` GPU VAs.
pub const PAGE_ALIGN_4K: u64 = 4096;
/// 64 KiB minimum DG2 VRAM page granularity.
pub const VRAM_MIN_PAGE_64K: u64 = 64 * 1024;
/// 2 MiB alignment for VRAM GPU virtual addresses (and large VRAM BO sizes).
pub const VRAM_ALIGN_2MIB: u64 = 2 * 1024 * 1024;
/// Default deterministic GPU VA base (`64 GiB`, safely inside canonical 48-bit DG2 PPGTT).
pub const DEFAULT_VA_BASE: u64 = 0x0000_0010_0000_0000;
/// Upper bound of the bump-allocated GPU VA pool (`64 TiB`), leaving `[64 TiB, 128 TiB)` free
/// for Linux x86_64 user `mmap` VAs bound with `CPU VA == GPU VA` (`PinnedHostBuffer` SVM).
pub(crate) const XE_BUMP_VA_LIMIT: u64 = 0x0000_4000_0000_0000;

/// Round `value` up to the next multiple of power-of-two `align`.
#[must_use]
pub const fn align_up(value: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Compute canonical user-space GPU VA ceiling for `va_bits` (48-bit DG2 -> `0x0000_7fff_ffff_0000`).
///
/// Leaves bit `va_bits - 1` clear so every GPU VA stays in the lower canonical half
/// and reserves the top 64 KiB guard page.
pub fn canonical_va_limit(va_bits: u32) -> L0Result<u64> {
    if !(32..=57).contains(&va_bits) {
        return Err(L0Error::InvalidArgument(format!(
            "unsupported GPU va_bits {va_bits} (expected 32..=57)"
        )));
    }
    let half = 1u64 << (va_bits - 1);
    Ok(half - VRAM_MIN_PAGE_64K)
}

/// Deterministic GPU virtual address allocator respecting canonical PPGTT bounds,
/// power-of-two alignments (2 MiB for VRAM, 4 KiB for host/userptr), and range reuse.
#[derive(Debug)]
pub struct GpuVaAllocator {
    cursor: u64,
    limit: u64,
    free_ranges: Vec<(u64, u64)>,
}

impl GpuVaAllocator {
    /// Create a new allocator starting at `base` within the canonical range for `va_bits`.
    pub fn new(base: u64, va_bits: u32) -> L0Result<Self> {
        Self::with_limit(base, canonical_va_limit(va_bits)?)
    }

    /// Create an allocator over `[base, limit)` (e.g. a sub-window reserved from another allocator).
    pub fn with_limit(base: u64, limit: u64) -> L0Result<Self> {
        if base < PAGE_ALIGN_4K || !base.is_multiple_of(VRAM_ALIGN_2MIB) || base >= limit {
            return Err(L0Error::InvalidArgument(format!(
                "invalid VA allocator base 0x{base:x} for limit 0x{limit:x}"
            )));
        }
        Ok(Self {
            cursor: base,
            limit,
            free_ranges: Vec::new(),
        })
    }

    /// Allocate a non-overlapping `[addr, addr + size)` GPU VA range aligned to `align`.
    pub fn alloc(&mut self, size: u64, align: u64) -> L0Result<u64> {
        if size == 0 || !align.is_power_of_two() || align < PAGE_ALIGN_4K {
            return Err(L0Error::InvalidArgument(format!(
                "invalid VA alloc request: size={size}, align={align}"
            )));
        }
        let alloc_size = align_up(size, PAGE_ALIGN_4K)
            .ok_or_else(|| L0Error::InvalidArgument("VA allocation size overflow".into()))?;

        // Reuse the first free range that satisfies `align` and `alloc_size`.
        for idx in 0..self.free_ranges.len() {
            let (start, len) = self.free_ranges[idx];
            let Some(aligned) = align_up(start, align) else {
                continue;
            };
            let Some(end) = aligned.checked_add(alloc_size) else {
                continue;
            };
            let range_end = start + len;
            if end <= range_end {
                self.free_ranges.remove(idx);
                if aligned > start {
                    self.free_ranges.push((start, aligned - start));
                }
                if end < range_end {
                    self.free_ranges.push((end, range_end - end));
                }
                return Ok(aligned);
            }
        }

        let aligned = align_up(self.cursor, align)
            .ok_or_else(|| L0Error::InvalidArgument("GPU VA cursor overflow".into()))?;
        let end = aligned
            .checked_add(alloc_size)
            .ok_or_else(|| L0Error::InvalidArgument("GPU VA range overflow".into()))?;
        if end > self.limit {
            return Err(L0Error::InvalidArgument(format!(
                "GPU VA space exhausted: need 0x{alloc_size:x} at 0x{aligned:x} > limit 0x{:x}",
                self.limit
            )));
        }
        if aligned > self.cursor {
            self.free_ranges.push((self.cursor, aligned - self.cursor));
        }
        self.cursor = end;
        Ok(aligned)
    }

    /// Return a previously allocated VA range to the free list and coalesce adjacent spans.
    pub fn free(&mut self, addr: u64, size: u64) {
        let Some(alloc_size) = align_up(size, PAGE_ALIGN_4K) else {
            return;
        };
        if alloc_size == 0 {
            return;
        }
        self.free_ranges.push((addr, alloc_size));
        self.free_ranges.sort_unstable_by_key(|&(start, _)| start);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.free_ranges.len());
        for (start, len) in self.free_ranges.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.0 + last.1 == start {
                    last.1 += len;
                    continue;
                }
            }
            merged.push((start, len));
        }
        self.free_ranges = merged;
    }

    /// Maximum exclusive GPU VA supported by this allocator.
    #[must_use]
    pub const fn limit(&self) -> u64 {
        self.limit
    }
}

/// Platform Page Attribute Table (PAT) indices used by `DRM_IOCTL_XE_VM_BIND`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XePatTable {
    /// Write-Back cached, 1-way coherent (valid for VRAM, SYSMEM WB, and USERPTR on DG2).
    pub wb: u16,
    /// Write-Combined (`COH_NONE`).
    pub wc: u16,
    /// Write-Through (`COH_NONE`).
    pub wt: u16,
    /// Uncached (`COH_NONE`).
    pub uc: u16,
}

impl XePatTable {
    /// DG2 / Alchemist (Arc A770) PAT table from Linux `drivers/gpu/drm/xe/xe_pat.c`.
    #[must_use]
    pub const fn dg2() -> Self {
        Self {
            wb: DG2_PAT_INDEX_WB,
            wc: DG2_PAT_INDEX_WC,
            wt: DG2_PAT_INDEX_WT,
            uc: DG2_PAT_INDEX_UC,
        }
    }

    /// Xe2 / Battlemage (`bmg-g21`) PAT table from Linux `drivers/gpu/drm/xe/xe_pat.c`.
    #[must_use]
    pub const fn xe2() -> Self {
        Self {
            wb: XE2_PAT_INDEX_WB,
            wc: XE2_PAT_INDEX_WC,
            wt: XE2_PAT_INDEX_WT,
            uc: XE2_PAT_INDEX_UC,
        }
    }
}

/// Command-streamer hardware generation selecting packet layouts and cache attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XeGen {
    /// Gen12.5 Xe-HPG (`DG2` / Arc Alchemist, `acm-g1x`): Mesa `gen125.xml` packets.
    Gen125,
    /// Xe2-HPG (`BMG` / Arc Battlemage, `bmg-g21`): Mesa `xe2.xml` packets.
    Xe2,
}

impl XeGen {
    /// Packet generation of an AOT architecture tag, or `None` when `xe_direct` has no encoder.
    #[must_use]
    pub const fn from_arch(arch: &str) -> Option<Self> {
        match arch.as_bytes() {
            b"acm-g10" | b"acm-g11" | b"acm-g12" => Some(Self::Gen125),
            b"bmg-g21" => Some(Self::Xe2),
            _ => None,
        }
    }

    /// Packet generation of an Intel PCI device ID.
    #[must_use]
    pub fn from_device_id(device_id: u16) -> Option<Self> {
        intel_gpu_arch(0x8086, u32::from(device_id)).and_then(Self::from_arch)
    }

    /// `DRM_IOCTL_XE_VM_BIND` PAT indices.
    #[must_use]
    pub const fn pat_table(self) -> XePatTable {
        match self {
            Self::Gen125 => XePatTable::dg2(),
            Self::Xe2 => XePatTable::xe2(),
        }
    }

    /// L3-cached MOCS index for state, stateless data and post-sync writes.
    #[must_use]
    pub const fn mocs_wb(self) -> u32 {
        match self {
            Self::Gen125 => DG2_MOCS_WB,
            Self::Xe2 => XE2_MOCS_WB,
        }
    }

    /// MOCS index for stateless data-port accesses (kernel loads/stores through pointers).
    ///
    /// Xe2 defers to PAT so each buffer's `XeMemoryPolicy` PAT (UC for `StreamingWeight`)
    /// governs L3 caching; its WB/UC MOCS entries would override the PAT for every buffer.
    #[must_use]
    pub const fn mocs_stateless(self) -> u32 {
        match self {
            Self::Gen125 => DG2_MOCS_WB,
            Self::Xe2 => XE2_MOCS_DEFER_TO_PAT,
        }
    }

    /// L3-bypassing MOCS index for streamed read-once data.
    #[must_use]
    pub const fn mocs_uc(self) -> u32 {
        match self {
            Self::Gen125 => DG2_MOCS_UC_NON_COH,
            Self::Xe2 => XE2_MOCS_UC,
        }
    }

    /// MOCS index for `XY_BLOCK_COPY_BLT` surfaces (DG2 needs `GO:Memory` for DMA visibility).
    #[must_use]
    pub const fn mocs_blt(self) -> u32 {
        match self {
            Self::Gen125 => DG2_MOCS_UC,
            Self::Xe2 => XE2_MOCS_UC,
        }
    }
}

/// Hardware capabilities and topology queried via `DRM_IOCTL_XE_DEVICE_QUERY`.
#[derive(Debug, Clone)]
pub struct XeDeviceInfo {
    /// PCI device ID (e.g. `0x56a0` for Intel Arc A770).
    pub device_id: u16,
    /// PCI revision ID.
    pub revision: u8,
    /// Raw `DRM_XE_QUERY_CONFIG_FLAGS` bitmask.
    pub config_flags: u64,
    /// Minimum page alignment required by this device.
    pub min_alignment: u64,
    /// Maximum virtual address width in bits (48 on DG2).
    pub va_bits: u32,
    /// Highest available exec queue priority.
    pub max_exec_queue_priority: u64,
    /// All GTs exposed by the device.
    pub gts: Vec<DrmXeGt>,
    /// Memory regions (SYSMEM + VRAM instances).
    pub mem_regions: Vec<DrmXeMemRegion>,
    /// All hardware engine class/instance tuples.
    pub engines: Vec<DrmXeEngineClassInstance>,
    /// Raw `DRM_XE_DEVICE_QUERY_HWCONFIG` key-value words (empty if unsupported).
    pub hwconfig: Vec<u32>,
    /// Enabled EUs on the main GT (`DSS count x EUs per DSS` from `DRM_XE_DEVICE_QUERY_GT_TOPOLOGY`,
    /// `0` if unsupported).
    pub total_eus: u32,
    /// Packet generation (derived from `device_id`).
    pub gen: XeGen,
}

impl XeDeviceInfo {
    /// Platform PAT index table.
    #[must_use]
    pub const fn pat(&self) -> XePatTable {
        self.gen.pat_table()
    }

    /// Returns `true` if the device reports usable discrete VRAM.
    #[must_use]
    pub const fn has_vram(&self) -> bool {
        (self.config_flags & DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM) != 0
    }

    /// Return the primary VRAM memory region, if present.
    #[must_use]
    pub fn vram_region(&self) -> Option<&DrmXeMemRegion> {
        self.mem_regions
            .iter()
            .find(|r| r.mem_class == DRM_XE_MEM_REGION_CLASS_VRAM)
    }

    /// Return the system memory region, if present.
    #[must_use]
    pub fn sysmem_region(&self) -> Option<&DrmXeMemRegion> {
        self.mem_regions
            .iter()
            .find(|r| r.mem_class == DRM_XE_MEM_REGION_CLASS_SYSMEM)
    }

    /// Return the main compute/graphics GT, if present.
    #[must_use]
    pub fn main_gt(&self) -> Option<&DrmXeGt> {
        self.gts
            .iter()
            .find(|gt| gt.gt_type == DRM_XE_QUERY_GT_TYPE_MAIN)
            .or_else(|| self.gts.first())
    }

    /// Return all compute engines (`CCS`).
    #[must_use]
    pub fn compute_engines(&self) -> Vec<DrmXeEngineClassInstance> {
        self.engines
            .iter()
            .copied()
            .filter(|e| e.engine_class == DRM_XE_ENGINE_CLASS_COMPUTE)
            .collect()
    }

    /// Return all blitter/copy engines (`BCS`).
    #[must_use]
    pub fn copy_engines(&self) -> Vec<DrmXeEngineClassInstance> {
        self.engines
            .iter()
            .copied()
            .filter(|e| e.engine_class == DRM_XE_ENGINE_CLASS_COPY)
            .collect()
    }

    /// Total reported VRAM size across all VRAM regions.
    #[must_use]
    pub fn total_vram_bytes(&self) -> u64 {
        self.mem_regions
            .iter()
            .filter(|r| r.mem_class == DRM_XE_MEM_REGION_CLASS_VRAM)
            .map(|r| r.total_size)
            .sum()
    }
}

/// Callback invoked before any `DRM_IOCTL_XE_VM_BIND` (MAP or UNMAP) on an LR-mode VM so
/// armed persistent CCS rings cleanly drain and exit before PPGTT tables are modified.
pub(crate) type PreVmBindHook = dyn Fn() + Send + Sync;

/// Shared inner state owned by [`XeDevice`] and referenced by live [`super::XeBuffer`] handles
/// so buffers always unbind and close before the VM and DRM file descriptor are torn down.
pub(crate) struct XeDeviceInner {
    file: File,
    info: XeDeviceInfo,
    vm_id: u32,
    ccs_queue_id: u32,
    bcs_queue_id: u32,
    va_alloc: Mutex<GpuVaAllocator>,
    vram_used_bytes: AtomicU64,
    vram_budget_bytes: u64,
    vm_bind_seq: AtomicU64,
    pre_vm_bind_hooks: Mutex<Vec<Weak<PreVmBindHook>>>,
}

impl XeDeviceInner {
    #[inline]
    pub(crate) fn fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    #[inline]
    pub(crate) fn info(&self) -> &XeDeviceInfo {
        &self.info
    }

    #[inline]
    pub(crate) const fn vm_id(&self) -> u32 {
        self.vm_id
    }

    #[inline]
    pub(crate) fn vram_used_bytes(&self) -> u64 {
        self.vram_used_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) const fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    pub(crate) fn alloc_va(&self, size: u64, align: u64) -> L0Result<u64> {
        let mut guard = self
            .va_alloc
            .lock()
            .map_err(|_| L0Error::InvalidArgument("VA allocator mutex poisoned".into()))?;
        guard.alloc(size, align)
    }

    pub(crate) fn free_va(&self, addr: u64, size: u64) {
        if let Ok(mut guard) = self.va_alloc.lock() {
            guard.free(addr, size);
        }
    }

    pub(crate) fn reserve_vram(&self, bytes: u64) -> L0Result<()> {
        let mut cur = self.vram_used_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes).ok_or_else(|| {
                L0Error::InvalidArgument("VRAM reservation arithmetic overflow".into())
            })?;
            if next > self.vram_budget_bytes {
                return Err(L0Error::InvalidArgument(format!(
                    "xe_direct VRAM budget exceeded: requested {bytes} B with {cur} B used \
                     (limit {} B)",
                    self.vram_budget_bytes
                )));
            }
            match self.vram_used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    pub(crate) fn release_vram(&self, bytes: u64) {
        self.vram_used_bytes.fetch_sub(bytes, Ordering::AcqRel);
    }

    pub(crate) fn run_pre_vm_bind_hooks(&self) {
        let hooks: Vec<Arc<PreVmBindHook>> = {
            let mut guard = self
                .pre_vm_bind_hooks
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.retain(|w| w.strong_count() > 0);
            guard.iter().filter_map(Weak::upgrade).collect()
        };
        for hook in hooks {
            hook();
        }
    }

    pub(crate) fn vm_bind_sync(&self, op: DrmXeVmBindOp, timeout_ns: i64) -> L0Result<()> {
        if timeout_ns <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "vm_bind_sync timeout must be positive nanoseconds, got {timeout_ns}"
            )));
        }
        self.run_pre_vm_bind_hooks();
        let target_val = self.vm_bind_seq.fetch_add(1, Ordering::Relaxed) + 1;
        // Allocate the user fence on the heap so if `wait_user_fence` ever times out
        // or fails, we intentionally leak the 8-byte slot rather than allowing KMD to
        // write into freed stack memory.
        let fence_box = Box::new(AtomicU64::new(0));
        let fence_ptr = Box::into_raw(fence_box);
        let fence_addr = fence_ptr as u64;
        let sync = DrmXeSync::signal_user_fence(fence_addr, target_val);
        let mut bind = DrmXeVmBind::single(self.vm_id, 0, op, std::ptr::from_ref(&sync) as u64, 1);

        // SAFETY: `self.fd()` is an open DRM xe fd and `bind` points to live `sync`.
        if let Err(err) = unsafe { ioctl_retry(self.fd(), DRM_IOCTL_XE_VM_BIND, &mut bind) } {
            // Reclaim only because the ioctl itself failed synchronously before queuing.
            // SAFETY: `fence_ptr` was created by `Box::into_raw` and the kernel rejected the bind.
            let _ = unsafe { Box::from_raw(fence_ptr) };
            return Err(L0Error::Io(io::Error::new(
                err.kind(),
                format!("DRM_IOCTL_XE_VM_BIND (op={}) failed: {err}", op.op),
            )));
        }

        let wait_res = self.wait_user_fence_raw(
            fence_addr,
            target_val,
            DRM_XE_UFENCE_WAIT_OP_GTE,
            u64::MAX,
            timeout_ns,
            0,
        );
        if wait_res.is_ok() {
            // SAFETY: The kernel has signaled `fence_ptr` and no longer references it.
            let _ = unsafe { Box::from_raw(fence_ptr) };
        }
        wait_res
    }

    pub(crate) fn wait_user_fence_raw(
        &self,
        cpu_addr: u64,
        value: u64,
        op: u16,
        mask: u64,
        timeout_ns: i64,
        exec_queue_id: u32,
    ) -> L0Result<()> {
        if cpu_addr == 0 || !cpu_addr.is_multiple_of(8) {
            return Err(L0Error::InvalidArgument(format!(
                "user fence address 0x{cpu_addr:x} must be non-null and 8-byte aligned"
            )));
        }
        if timeout_ns <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "wait_user_fence timeout must be positive nanoseconds, got {timeout_ns}"
            )));
        }
        let mut wait = DrmXeWaitUserFence {
            extensions: 0,
            addr: cpu_addr,
            op,
            flags: 0,
            pad: 0,
            value,
            mask,
            timeout: timeout_ns,
            exec_queue_id,
            pad2: 0,
            reserved: [0; 2],
        };
        // SAFETY: `self.fd()` is open, `wait` matches kernel ABI, and `cpu_addr` is a mapped qword.
        unsafe { ioctl_retry(self.fd(), DRM_IOCTL_XE_WAIT_USER_FENCE, &mut wait) }.map_err(|err| {
            if err.raw_os_error() == Some(LINUX_ETIME) {
                L0Error::Io(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "DRM_IOCTL_XE_WAIT_USER_FENCE timed out after {timeout_ns} ns \
                         (queue={exec_queue_id}, target={value})"
                    ),
                ))
            } else {
                L0Error::Io(io::Error::new(
                    err.kind(),
                    format!(
                        "DRM_IOCTL_XE_WAIT_USER_FENCE failed (queue={exec_queue_id}, \
                         target={value}): {err}"
                    ),
                ))
            }
        })
    }
}

impl Drop for XeDeviceInner {
    fn drop(&mut self) {
        for queue_id in [self.ccs_queue_id, self.bcs_queue_id] {
            if queue_id != 0 {
                let mut destroy = DrmXeExecQueueDestroy {
                    exec_queue_id: queue_id,
                    pad: 0,
                    reserved: [0; 2],
                };
                // SAFETY: `self.fd()` is open and `queue_id` was created on it.
                let _ = unsafe {
                    ioctl_retry(self.fd(), DRM_IOCTL_XE_EXEC_QUEUE_DESTROY, &mut destroy)
                };
            }
        }
        if self.vm_id != 0 {
            let mut destroy = DrmXeVmDestroy {
                vm_id: self.vm_id,
                pad: 0,
                reserved: [0; 2],
            };
            // SAFETY: `self.fd()` is open and `vm_id` was created on it.
            let _ = unsafe { ioctl_retry(self.fd(), DRM_IOCTL_XE_VM_DESTROY, &mut destroy) };
        }
    }
}

/// Contiguous GPU VA range reserved from an [`XeDevice`] and sub-allocated independently,
/// e.g. the shared instruction window that gives every module one `instruction_base_va`.
pub struct XeVaWindow {
    device: Arc<XeDeviceInner>,
    base: u64,
    size: u64,
    alloc: Mutex<GpuVaAllocator>,
}

impl XeVaWindow {
    /// Reserve `size` bytes (`2 MiB` aligned) of GPU VA without backing memory.
    pub fn reserve(device: &XeDevice, size: u64) -> L0Result<Arc<Self>> {
        let inner = device.inner();
        let base = inner.alloc_va(size, VRAM_ALIGN_2MIB)?;
        match GpuVaAllocator::with_limit(base, base + size) {
            Ok(alloc) => Ok(Arc::new(Self {
                device: Arc::clone(inner),
                base,
                size,
                alloc: Mutex::new(alloc),
            })),
            Err(err) => {
                inner.free_va(base, size);
                Err(err)
            }
        }
    }

    /// First GPU VA of the window.
    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }

    pub(crate) fn alloc(&self, size: u64, align: u64) -> L0Result<u64> {
        self.alloc
            .lock()
            .map_err(|_| L0Error::InvalidArgument("VA window mutex poisoned".into()))?
            .alloc(size, align)
    }

    pub(crate) fn free(&self, addr: u64, size: u64) {
        if let Ok(mut guard) = self.alloc.lock() {
            guard.free(addr, size);
        }
    }
}

impl Drop for XeVaWindow {
    fn drop(&mut self) {
        self.device.free_va(self.base, self.size);
    }
}

/// Direct `xe.ko` GPU device handle owning an LR-mode VM, default CCS compute queue,
/// default BCS copy queue, deterministic VA allocator, and strict VRAM budget cap.
#[derive(Clone)]
pub struct XeDevice {
    inner: Arc<XeDeviceInner>,
}

impl XeDevice {
    /// Open the default Linux DRM render node (`/dev/dri/renderD128`) with the
    /// default `96 MiB` VRAM cap.
    pub fn open_default() -> L0Result<Self> {
        Self::open_with_vram_budget(DEFAULT_RENDER_NODE, DEFAULT_VRAM_BUDGET_BYTES)
    }

    /// Open a specific DRM render node with the default `96 MiB` VRAM cap.
    pub fn open(path: impl AsRef<Path>) -> L0Result<Self> {
        Self::open_with_vram_budget(path, DEFAULT_VRAM_BUDGET_BYTES)
    }

    /// Open a DRM render node with an explicit VRAM budget in bytes.
    pub fn open_with_vram_budget(path: impl AsRef<Path>, vram_budget_bytes: u64) -> L0Result<Self> {
        Self::open_with(path.as_ref(), |_| vram_budget_bytes)
    }

    /// Open a DRM render node whose VRAM budget is the full device VRAM reported by `DEVICE_QUERY`.
    pub fn open_with_device_vram_budget(path: impl AsRef<Path>) -> L0Result<Self> {
        Self::open_with(path.as_ref(), XeDeviceInfo::total_vram_bytes)
    }

    fn open_with(path: &Path, budget: impl FnOnce(&XeDeviceInfo) -> u64) -> L0Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let fd = file.as_raw_fd();
        let info = query_device_info(fd)?;
        let vram_budget_bytes = budget(&info);
        if vram_budget_bytes == 0 {
            return Err(L0Error::InvalidArgument(
                "vram_budget_bytes must be non-zero".into(),
            ));
        }

        let vm_id = create_lr_vm(fd)?;
        let ccs_engines = info.compute_engines();
        let first_ccs = *ccs_engines.first().ok_or(L0Error::NoComputeQueueGroup)?;
        let ccs_queue_id = match create_exec_queue_raw(fd, vm_id, &[first_ccs], 0) {
            Ok(id) => id,
            Err(err) => {
                destroy_vm_raw(fd, vm_id);
                return Err(err);
            }
        };

        let copy_engines = info.copy_engines();
        let bcs_queue_id = match copy_engines.first() {
            Some(&first_bcs) => match create_exec_queue_raw(fd, vm_id, &[first_bcs], 0) {
                Ok(id) => id,
                Err(err) => {
                    destroy_exec_queue_raw(fd, ccs_queue_id);
                    destroy_vm_raw(fd, vm_id);
                    return Err(err);
                }
            },
            None => 0,
        };

        let bump_limit = canonical_va_limit(info.va_bits)?.min(XE_BUMP_VA_LIMIT);
        let va_alloc = GpuVaAllocator::with_limit(DEFAULT_VA_BASE, bump_limit)?;
        Ok(Self {
            inner: Arc::new(XeDeviceInner {
                file,
                info,
                vm_id,
                ccs_queue_id,
                bcs_queue_id,
                va_alloc: Mutex::new(va_alloc),
                vram_used_bytes: AtomicU64::new(0),
                vram_budget_bytes,
                vm_bind_seq: AtomicU64::new(0),
                pre_vm_bind_hooks: Mutex::new(Vec::new()),
            }),
        })
    }

    pub(crate) fn register_pre_vm_bind_hook(&self, hook: Weak<PreVmBindHook>) {
        let mut guard = self
            .inner
            .pre_vm_bind_hooks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.retain(|w| w.strong_count() > 0);
        guard.push(hook);
    }

    #[inline]
    pub(crate) fn vm_bind_seq(&self) -> u64 {
        self.inner.vm_bind_seq.load(Ordering::Acquire)
    }

    pub(crate) fn inner(&self) -> &Arc<XeDeviceInner> {
        &self.inner
    }

    /// Return queried hardware topology and capability metadata.
    #[must_use]
    pub fn info(&self) -> &XeDeviceInfo {
        self.inner.info()
    }

    /// Return the LR-mode VM identifier.
    #[must_use]
    pub fn vm_id(&self) -> u32 {
        self.inner.vm_id()
    }

    /// Return the default CCS (compute) exec queue ID.
    #[must_use]
    pub fn ccs_queue_id(&self) -> u32 {
        self.inner.ccs_queue_id
    }

    /// Return the default BCS (copy/blitter) exec queue ID, or `0` if none exists.
    #[must_use]
    pub fn bcs_queue_id(&self) -> u32 {
        self.inner.bcs_queue_id
    }

    /// Current live VRAM allocation bytes tracked by this device handle.
    #[must_use]
    pub fn vram_used_bytes(&self) -> u64 {
        self.inner.vram_used_bytes()
    }

    /// Configured hard VRAM budget in bytes.
    #[must_use]
    pub fn vram_budget_bytes(&self) -> u64 {
        self.inner.vram_budget_bytes()
    }

    /// Create an additional exec queue attached to this device's LR VM.
    pub fn create_exec_queue(
        &self,
        instances: &[DrmXeEngineClassInstance],
        flags: u32,
    ) -> L0Result<u32> {
        create_exec_queue_raw(self.inner.fd(), self.inner.vm_id(), instances, flags)
    }

    /// Destroy an exec queue previously created via [`Self::create_exec_queue`].
    pub fn destroy_exec_queue(&self, exec_queue_id: u32) -> L0Result<()> {
        let mut destroy = DrmXeExecQueueDestroy {
            exec_queue_id,
            pad: 0,
            reserved: [0; 2],
        };
        // SAFETY: `self.inner.fd()` is open and `destroy` matches kernel ABI.
        unsafe {
            ioctl_retry(
                self.inner.fd(),
                DRM_IOCTL_XE_EXEC_QUEUE_DESTROY,
                &mut destroy,
            )
        }?;
        Ok(())
    }

    /// Query whether an exec queue has been banned by `xe.ko` (e.g. after a GPU hang).
    pub fn is_queue_banned(&self, exec_queue_id: u32) -> L0Result<bool> {
        let mut prop = DrmXeExecQueueGetProperty {
            extensions: 0,
            exec_queue_id,
            property: DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN,
            value: 0,
            reserved: [0; 2],
        };
        // SAFETY: `self.inner.fd()` is open and `prop` matches kernel ABI.
        unsafe {
            ioctl_retry(
                self.inner.fd(),
                DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY,
                &mut prop,
            )
        }?;
        Ok(prop.value != 0)
    }

    /// Execute a synchronous single-op `VM_BIND` using a user fence with finite timeout.
    pub fn vm_bind_sync(&self, op: DrmXeVmBindOp, timeout_ns: i64) -> L0Result<()> {
        self.inner.vm_bind_sync(op, timeout_ns)
    }

    /// Submit a single batch buffer at `batch_gpu_va` to `exec_queue_id`.
    pub fn exec(&self, exec_queue_id: u32, batch_gpu_va: u64, syncs: &[DrmXeSync]) -> L0Result<()> {
        if exec_queue_id == 0 {
            return Err(L0Error::InvalidArgument(
                "exec_queue_id must be non-zero".into(),
            ));
        }
        if batch_gpu_va == 0 || !batch_gpu_va.is_multiple_of(8) {
            return Err(L0Error::InvalidArgument(format!(
                "batch_gpu_va 0x{batch_gpu_va:x} must be non-zero and 8-byte aligned"
            )));
        }
        let num_syncs = u32::try_from(syncs.len())
            .map_err(|_| L0Error::InvalidArgument("sync count exceeds u32::MAX".into()))?;
        let syncs_ptr = if syncs.is_empty() {
            0
        } else {
            syncs.as_ptr() as u64
        };
        let mut exec = DrmXeExec {
            extensions: 0,
            exec_queue_id,
            num_syncs,
            syncs: syncs_ptr,
            address: batch_gpu_va,
            num_batch_buffer: 1,
            pad: [0; 3],
            reserved: [0; 2],
        };
        // SAFETY: `self.inner.fd()` is open, `exec` matches kernel ABI, and `syncs` lives across the ioctl.
        unsafe { ioctl_retry(self.inner.fd(), DRM_IOCTL_XE_EXEC, &mut exec) }.map_err(|err| {
            L0Error::Io(io::Error::new(
                err.kind(),
                format!(
                    "DRM_IOCTL_XE_EXEC failed (queue={exec_queue_id}, va=0x{batch_gpu_va:x}): {err}"
                ),
            ))
        })
    }

    /// Submit a batch buffer to the default CCS compute exec queue.
    pub fn exec_ccs(&self, batch_gpu_va: u64, syncs: &[DrmXeSync]) -> L0Result<()> {
        self.exec(self.ccs_queue_id(), batch_gpu_va, syncs)
    }

    /// Submit a batch buffer to the default BCS copy/blitter exec queue.
    pub fn exec_bcs(&self, batch_gpu_va: u64, syncs: &[DrmXeSync]) -> L0Result<()> {
        let q = self.bcs_queue_id();
        if q == 0 {
            return Err(L0Error::InvalidArgument(
                "device has no BCS copy exec queue".into(),
            ));
        }
        self.exec(q, batch_gpu_va, syncs)
    }

    /// Wait on a CPU-visible [`AtomicU64`] user fence via `DRM_IOCTL_XE_WAIT_USER_FENCE`.
    pub fn wait_user_fence(
        &self,
        fence: &AtomicU64,
        value: u64,
        op: u16,
        mask: u64,
        timeout_ns: i64,
        exec_queue_id: u32,
    ) -> L0Result<()> {
        self.inner.wait_user_fence_raw(
            std::ptr::from_ref(fence) as u64,
            value,
            op,
            mask,
            timeout_ns,
            exec_queue_id,
        )
    }

    /// Wait on a qword-aligned CPU address (e.g. inside a mapped host BO) via `WAIT_USER_FENCE`.
    ///
    /// # Safety
    /// `cpu_addr` must point to a valid, mapped, qword-aligned readable 64-bit word
    /// for the entire duration of the wait call.
    pub unsafe fn wait_user_fence_addr(
        &self,
        cpu_addr: u64,
        value: u64,
        op: u16,
        mask: u64,
        timeout_ns: i64,
        exec_queue_id: u32,
    ) -> L0Result<()> {
        self.inner
            .wait_user_fence_raw(cpu_addr, value, op, mask, timeout_ns, exec_queue_id)
    }
}

fn create_lr_vm(fd: RawFd) -> L0Result<u32> {
    let mut create = DrmXeVmCreate {
        extensions: 0,
        flags: DRM_XE_VM_CREATE_FLAG_LR_MODE,
        vm_id: 0,
        reserved: [0; 2],
    };
    // SAFETY: `fd` is an open DRM xe descriptor and `create` matches kernel ABI.
    unsafe { ioctl_retry(fd, DRM_IOCTL_XE_VM_CREATE, &mut create) }?;
    Ok(create.vm_id)
}

fn destroy_vm_raw(fd: RawFd, vm_id: u32) {
    let mut destroy = DrmXeVmDestroy {
        vm_id,
        pad: 0,
        reserved: [0; 2],
    };
    // SAFETY: `fd` is open and `vm_id` was created on it.
    let _ = unsafe { ioctl_retry(fd, DRM_IOCTL_XE_VM_DESTROY, &mut destroy) };
}

fn create_exec_queue_raw(
    fd: RawFd,
    vm_id: u32,
    instances: &[DrmXeEngineClassInstance],
    flags: u32,
) -> L0Result<u32> {
    if instances.is_empty() {
        return Err(L0Error::InvalidArgument(
            "exec queue requires at least one engine instance".into(),
        ));
    }
    let num_placements = u16::try_from(instances.len())
        .map_err(|_| L0Error::InvalidArgument("too many engine placements".into()))?;
    let mut create = DrmXeExecQueueCreate {
        extensions: 0,
        width: 1,
        num_placements,
        vm_id,
        flags,
        exec_queue_id: 0,
        instances: instances.as_ptr() as u64,
        reserved: [0; 2],
    };
    // SAFETY: `fd` is open and `instances` remains valid for the duration of the ioctl.
    unsafe { ioctl_retry(fd, DRM_IOCTL_XE_EXEC_QUEUE_CREATE, &mut create) }?;
    Ok(create.exec_queue_id)
}

fn destroy_exec_queue_raw(fd: RawFd, exec_queue_id: u32) {
    let mut destroy = DrmXeExecQueueDestroy {
        exec_queue_id,
        pad: 0,
        reserved: [0; 2],
    };
    // SAFETY: `fd` is open and `exec_queue_id` was created on it.
    let _ = unsafe { ioctl_retry(fd, DRM_IOCTL_XE_EXEC_QUEUE_DESTROY, &mut destroy) };
}

fn query_raw_bytes(fd: RawFd, query_id: u32) -> io::Result<Vec<u8>> {
    let mut q = DrmXeDeviceQuery {
        extensions: 0,
        query: query_id,
        size: 0,
        data: 0,
        reserved: [0; 2],
    };
    // SAFETY: `fd` is open and `size == 0` queries the required buffer size.
    unsafe { ioctl_retry(fd, DRM_IOCTL_XE_DEVICE_QUERY, &mut q) }?;
    if q.size == 0 {
        return Ok(Vec::new());
    }
    let byte_len = q.size as usize;
    // Allocate 8-byte aligned backing storage via `Vec<u64>` then copy into exact byte length.
    let mut aligned = vec![0u64; byte_len.div_ceil(8)];
    q.data = aligned.as_mut_ptr() as u64;
    // SAFETY: `aligned` holds at least `q.size` writable bytes and is 8-byte aligned.
    unsafe { ioctl_retry(fd, DRM_IOCTL_XE_DEVICE_QUERY, &mut q) }?;
    let bytes: Vec<u8> = aligned
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .take(byte_len)
        .collect();
    Ok(bytes)
}

fn query_device_info(fd: RawFd) -> L0Result<XeDeviceInfo> {
    let config_raw = query_raw_bytes(fd, DRM_XE_DEVICE_QUERY_CONFIG)?;
    let (device_id, revision, config_flags, min_alignment, va_bits, max_exec_queue_priority) =
        parse_query_config(&config_raw)?;

    let gt_raw = query_raw_bytes(fd, DRM_XE_DEVICE_QUERY_GT_LIST)?;
    let gts = parse_query_gt_list(&gt_raw)?;

    let mem_raw = query_raw_bytes(fd, DRM_XE_DEVICE_QUERY_MEM_REGIONS)?;
    let mem_regions = parse_query_mem_regions(&mem_raw)?;

    let eng_raw = query_raw_bytes(fd, DRM_XE_DEVICE_QUERY_ENGINES)?;
    let engines = parse_query_engines(&eng_raw)?;

    let hwconfig = match query_raw_bytes(fd, DRM_XE_DEVICE_QUERY_HWCONFIG) {
        Ok(raw) => parse_hwconfig_words(&raw),
        Err(_) => Vec::new(),
    };
    let main_gt_id = gts
        .iter()
        .find(|gt| gt.gt_type == DRM_XE_QUERY_GT_TYPE_MAIN)
        .map_or(0, |gt| gt.gt_id);
    let total_eus = query_raw_bytes(fd, DRM_XE_DEVICE_QUERY_GT_TOPOLOGY)
        .map_or(0, |raw| parse_query_topology_eus(&raw, main_gt_id));

    Ok(XeDeviceInfo {
        device_id,
        revision,
        config_flags,
        min_alignment,
        va_bits,
        max_exec_queue_priority,
        gts,
        mem_regions,
        engines,
        hwconfig,
        total_eus,
        gen: XeGen::from_device_id(device_id).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "xe device 0x{device_id:04x} has no xe_direct packet generation"
            ))
        })?,
    })
}

fn read_unaligned_struct<T: Copy>(bytes: &[u8], offset: usize, label: &str) -> L0Result<T> {
    let end = offset
        .checked_add(size_of::<T>())
        .ok_or_else(|| L0Error::InvalidArgument(format!("{label}: offset overflow")))?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "{label}: truncated query payload (need {end} bytes, got {})",
            bytes.len()
        ))
    })?;
    // SAFETY: `T` is a plain `#[repr(C)]` `Copy` POD struct and `slice` has exact length `size_of::<T>()`.
    Ok(unsafe { std::ptr::read_unaligned(slice.as_ptr().cast::<T>()) })
}

/// Parse raw bytes returned by `DRM_XE_DEVICE_QUERY_CONFIG`.
pub(crate) fn parse_query_config(raw: &[u8]) -> L0Result<(u16, u8, u64, u64, u32, u64)> {
    let hdr: DrmXeQueryConfigHeader = read_unaligned_struct(raw, 0, "query_config")?;
    let count = hdr.num_params as usize;
    let mut params = Vec::with_capacity(count);
    for i in 0..count {
        let off = size_of::<DrmXeQueryConfigHeader>() + i * size_of::<u64>();
        params.push(read_unaligned_struct::<u64>(raw, off, "query_config[i]")?);
    }
    let rev_dev = *params
        .get(DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID)
        .unwrap_or(&0);
    let device_id = (rev_dev & 0xFFFF) as u16;
    let revision = ((rev_dev >> 16) & 0xFF) as u8;
    let config_flags = *params.get(DRM_XE_QUERY_CONFIG_FLAGS).unwrap_or(&0);
    let min_alignment = *params
        .get(DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT)
        .unwrap_or(&4096);
    let va_bits = *params.get(DRM_XE_QUERY_CONFIG_VA_BITS).unwrap_or(&48) as u32;
    let max_prio = *params
        .get(DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY)
        .unwrap_or(&0);
    Ok((
        device_id,
        revision,
        config_flags,
        min_alignment,
        va_bits,
        max_prio,
    ))
}

/// Parse raw bytes returned by `DRM_XE_DEVICE_QUERY_GT_LIST`.
pub(crate) fn parse_query_gt_list(raw: &[u8]) -> L0Result<Vec<DrmXeGt>> {
    let hdr: DrmXeQueryGtListHeader = read_unaligned_struct(raw, 0, "query_gt_list")?;
    let count = hdr.num_gt as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = size_of::<DrmXeQueryGtListHeader>() + i * size_of::<DrmXeGt>();
        out.push(read_unaligned_struct::<DrmXeGt>(
            raw,
            off,
            "query_gt_list[i]",
        )?);
    }
    Ok(out)
}

/// Parse raw bytes returned by `DRM_XE_DEVICE_QUERY_MEM_REGIONS`.
pub(crate) fn parse_query_mem_regions(raw: &[u8]) -> L0Result<Vec<DrmXeMemRegion>> {
    let hdr: DrmXeQueryMemRegionsHeader = read_unaligned_struct(raw, 0, "query_mem_regions")?;
    let count = hdr.num_mem_regions as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = size_of::<DrmXeQueryMemRegionsHeader>() + i * size_of::<DrmXeMemRegion>();
        out.push(read_unaligned_struct::<DrmXeMemRegion>(
            raw,
            off,
            "query_mem_regions[i]",
        )?);
    }
    Ok(out)
}

/// Parse raw bytes returned by `DRM_XE_DEVICE_QUERY_ENGINES`.
pub(crate) fn parse_query_engines(raw: &[u8]) -> L0Result<Vec<DrmXeEngineClassInstance>> {
    let hdr: DrmXeQueryEnginesHeader = read_unaligned_struct(raw, 0, "query_engines")?;
    let count = hdr.num_engines as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = size_of::<DrmXeQueryEnginesHeader>() + i * size_of::<DrmXeEngine>();
        let eng: DrmXeEngine = read_unaligned_struct(raw, off, "query_engines[i]")?;
        out.push(eng.instance);
    }
    Ok(out)
}

/// Count enabled EUs on `gt_id` from raw `DRM_XE_DEVICE_QUERY_GT_TOPOLOGY` bytes
/// (`popcount(DSS_GEOMETRY | DSS_COMPUTE) * popcount(EU_PER_DSS)`).
pub(crate) fn parse_query_topology_eus(raw: &[u8], gt_id: u16) -> u32 {
    let hdr_len = size_of::<DrmXeQueryTopologyMaskHeader>();
    let (mut dss, mut eu_per_dss) = (Vec::<u8>::new(), 0u32);
    let mut off = 0usize;
    while let Ok(hdr) = read_unaligned_struct::<DrmXeQueryTopologyMaskHeader>(raw, off, "topology")
    {
        let start = off + hdr_len;
        let Some(mask) = raw.get(start..start + hdr.num_bytes as usize) else {
            break;
        };
        if hdr.gt_id == gt_id {
            match hdr.topo_type {
                DRM_XE_TOPO_DSS_GEOMETRY | DRM_XE_TOPO_DSS_COMPUTE => {
                    dss.resize(dss.len().max(mask.len()), 0);
                    dss.iter_mut().zip(mask).for_each(|(d, m)| *d |= m);
                }
                DRM_XE_TOPO_EU_PER_DSS | DRM_XE_TOPO_SIMD16_EU_PER_DSS => {
                    eu_per_dss = mask.iter().map(|b| b.count_ones()).sum();
                }
                _ => {}
            }
        }
        off = start + hdr.num_bytes as usize;
    }
    dss.iter().map(|b| b.count_ones()).sum::<u32>() * eu_per_dss
}

/// Parse raw `DRM_XE_DEVICE_QUERY_HWCONFIG` bytes into little-endian 32-bit words.
pub(crate) fn parse_hwconfig_words(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_bytes<T: Copy>(val: &T) -> Vec<u8> {
        // SAFETY: `T` is a plain `#[repr(C)]` `Copy` POD struct with initialized fields.
        let slice = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(val).cast::<u8>(), size_of::<T>())
        };
        slice.to_vec()
    }

    fn build_synthetic_mem_regions() -> Vec<u8> {
        let mut mem = to_bytes(&DrmXeQueryMemRegionsHeader {
            num_mem_regions: 2,
            pad: 0,
        });
        let sys = DrmXeMemRegion {
            mem_class: DRM_XE_MEM_REGION_CLASS_SYSMEM,
            instance: 0,
            min_page_size: 4096,
            total_size: 32 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let vram = DrmXeMemRegion {
            mem_class: DRM_XE_MEM_REGION_CLASS_VRAM,
            instance: 1,
            min_page_size: 65536,
            total_size: 16 * 1024 * 1024 * 1024,
            cpu_visible_size: 16 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        mem.extend(to_bytes(&sys));
        mem.extend(to_bytes(&vram));
        mem
    }

    fn build_synthetic_engines() -> Vec<u8> {
        let mut eng = to_bytes(&DrmXeQueryEnginesHeader {
            num_engines: 2,
            pad: 0,
        });
        eng.extend(to_bytes(&DrmXeEngine {
            instance: DrmXeEngineClassInstance {
                engine_class: DRM_XE_ENGINE_CLASS_COMPUTE,
                engine_instance: 0,
                gt_id: 0,
                pad: 0,
            },
            reserved: [0; 3],
        }));
        eng.extend(to_bytes(&DrmXeEngine {
            instance: DrmXeEngineClassInstance {
                engine_class: DRM_XE_ENGINE_CLASS_COPY,
                engine_instance: 0,
                gt_id: 0,
                pad: 0,
            },
            reserved: [0; 3],
        }));
        eng
    }

    #[test]
    fn parses_synthetic_device_queries_offline() {
        let mut cfg = to_bytes(&DrmXeQueryConfigHeader {
            num_params: 5,
            pad: 0,
        });
        let vals: [u64; 5] = [
            0x000c_56a0, // rev 0x0c, Arc A770 device_id 0x56a0
            DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM,
            65536,
            48,
            2,
        ];
        cfg.extend(vals.iter().flat_map(|v| v.to_ne_bytes()));
        let (dev_id, rev, flags, min_align, va_bits, max_prio) =
            parse_query_config(&cfg).expect("config");
        assert_eq!(dev_id, 0x56a0);
        assert_eq!(rev, 0x0c);
        assert_eq!(flags, DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM);
        assert_eq!(min_align, 65536);
        assert_eq!(va_bits, 48);
        assert_eq!(max_prio, 2);

        let regions = parse_query_mem_regions(&build_synthetic_mem_regions()).expect("regions");
        assert_eq!(regions.len(), 2);
        assert_eq!(regions[1].instance, 1);
        assert_eq!(regions[1].min_page_size, 65536);

        let engines = parse_query_engines(&build_synthetic_engines()).expect("engines");
        assert_eq!(engines.len(), 2);
        assert_eq!(engines[0].engine_class, DRM_XE_ENGINE_CLASS_COMPUTE);
        assert_eq!(engines[1].engine_class, DRM_XE_ENGINE_CLASS_COPY);

        let mut gt = to_bytes(&DrmXeQueryGtListHeader { num_gt: 1, pad: 0 });
        gt.extend(to_bytes(&DrmXeGt {
            gt_type: DRM_XE_QUERY_GT_TYPE_MAIN,
            tile_id: 0,
            gt_id: 0,
            reference_clock: 38_400_000,
            near_mem_regions: 0b10,
            far_mem_regions: 0b01,
            ..Default::default()
        }));
        let gts = parse_query_gt_list(&gt).expect("gts");
        assert_eq!(gts.len(), 1);
        assert_eq!(gts[0].reference_clock, 38_400_000);

        let info = XeDeviceInfo {
            device_id: dev_id,
            revision: rev,
            config_flags: flags,
            min_alignment: min_align,
            va_bits,
            max_exec_queue_priority: max_prio,
            gts,
            mem_regions: regions,
            engines,
            hwconfig: parse_hwconfig_words(&[1, 0, 0, 0, 2, 0, 0, 0]),
            total_eus: 0,
            gen: XeGen::Gen125,
        };
        assert!(info.has_vram());
        assert_eq!(info.vram_region().expect("vram").instance, 1);
        assert_eq!(info.sysmem_region().expect("sys").instance, 0);
        assert_eq!(info.compute_engines().len(), 1);
        assert_eq!(info.copy_engines().len(), 1);
        assert_eq!(info.total_vram_bytes(), 16 * 1024 * 1024 * 1024);
        assert_eq!(info.hwconfig, vec![1, 2]);
    }

    #[test]
    fn topology_eu_count_unions_dss_masks_on_the_requested_gt() {
        let mask = |gt_id: u16, topo_type: u16, bytes: &[u8]| {
            let mut v = to_bytes(&DrmXeQueryTopologyMaskHeader {
                gt_id,
                topo_type,
                num_bytes: bytes.len() as u32,
            });
            v.extend_from_slice(bytes);
            v
        };
        let raw = [
            mask(0, DRM_XE_TOPO_DSS_GEOMETRY, &[0xff, 0x0f]),
            mask(0, DRM_XE_TOPO_DSS_COMPUTE, &[0x0f, 0xf0]),
            mask(0, DRM_XE_TOPO_EU_PER_DSS, &[0xff, 0xff]),
            mask(1, DRM_XE_TOPO_DSS_COMPUTE, &[0xff, 0xff]),
        ]
        .concat();
        assert_eq!(parse_query_topology_eus(&raw, 0), 16 * 16);
        assert_eq!(parse_query_topology_eus(&raw[..4], 0), 0);
    }

    #[test]
    fn truncated_device_query_payload_is_rejected() {
        let bad = to_bytes(&DrmXeQueryMemRegionsHeader {
            num_mem_regions: 1,
            pad: 0,
        });
        assert!(parse_query_mem_regions(&bad).is_err());
        assert!(parse_query_config(&[0u8; 4]).is_err());
    }

    #[test]
    fn va_allocator_enforces_alignment_bounds_and_reuse() {
        let mut alloc = GpuVaAllocator::new(DEFAULT_VA_BASE, 48).expect("va alloc");
        assert_eq!(alloc.limit(), (1u64 << 47) - VRAM_MIN_PAGE_64K);

        let a = alloc.alloc(65536, VRAM_ALIGN_2MIB).expect("a");
        assert_eq!(a, DEFAULT_VA_BASE);
        assert_eq!(a % VRAM_ALIGN_2MIB, 0);

        let b = alloc.alloc(4096, PAGE_ALIGN_4K).expect("b");
        assert_eq!(b, DEFAULT_VA_BASE + 65536);

        let c = alloc.alloc(VRAM_ALIGN_2MIB, VRAM_ALIGN_2MIB).expect("c");
        assert_eq!(c, DEFAULT_VA_BASE + VRAM_ALIGN_2MIB);
        assert_eq!(c % VRAM_ALIGN_2MIB, 0);

        alloc.free(a, 65536);
        alloc.free(b, 4096);
        let reused = alloc.alloc(65536 + 4096, PAGE_ALIGN_4K).expect("reused");
        assert_eq!(reused, DEFAULT_VA_BASE);
    }

    #[test]
    fn va_allocator_rejects_invalid_inputs_and_exhaustion() {
        assert!(GpuVaAllocator::new(DEFAULT_VA_BASE, 16).is_err());
        assert!(GpuVaAllocator::new(PAGE_ALIGN_4K, 48).is_err());
        let mut alloc = GpuVaAllocator::new(DEFAULT_VA_BASE, 48).expect("alloc");
        assert!(alloc.alloc(0, PAGE_ALIGN_4K).is_err());
        assert!(alloc.alloc(4096, 3000).is_err());
        assert!(alloc.alloc(1u64 << 47, PAGE_ALIGN_4K).is_err());
    }
}
