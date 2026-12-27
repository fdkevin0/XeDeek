//! Direct `xe.ko` GPU virtual address allocator, VRAM/Host BO management, and `USERPTR` bindings.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;

use xedeek_core::MemoryClass;

use crate::error::{L0Error, L0Result};

use super::device::{
    align_up, canonical_va_limit, XeDevice, XeDeviceInner, XeGen, XeVaWindow, DEFAULT_VA_BASE,
    DEFAULT_WAIT_TIMEOUT_NS, PAGE_ALIGN_4K, VRAM_ALIGN_2MIB, VRAM_MIN_PAGE_64K, XE_BUMP_VA_LIMIT,
};
use super::uapi::{
    ioctl_retry, mmap_bo, munmap_bo, DrmGemClose, DrmXeGemCreate, DrmXeGemMmapOffset,
    DrmXeVmBindOp, DRM_IOCTL_GEM_CLOSE, DRM_IOCTL_XE_GEM_CREATE, DRM_IOCTL_XE_GEM_MMAP_OFFSET,
    DRM_XE_GEM_CPU_CACHING_WB, DRM_XE_GEM_CPU_CACHING_WC,
    DRM_XE_GEM_CREATE_FLAG_NEEDS_VISIBLE_VRAM, DRM_XE_VM_BIND_FLAG_READONLY,
};

/// Backing memory placement of an [`XeBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XeBufferPlacement {
    /// Discrete GPU local VRAM (counted against `vram_budget_bytes`).
    Vram,
    /// Coherent host system RAM (`SYSMEM`, CPU write-back mapped).
    System,
}

/// Platform-specific (DG2 / Xe2) page attributes, MOCS index, placement, and VA alignment
/// resolved from a vendor-agnostic [`MemoryClass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XeMemoryPolicy {
    /// Backing memory region (`Vram` vs `System`).
    pub placement: XeBufferPlacement,
    /// `DRM_IOCTL_XE_VM_BIND` Page Attribute Table (`pat_index`).
    pub pat_index: u16,
    /// `MEMORY_OBJECT_CONTROL_STATE` table index (unshifted).
    pub mocs_index: u32,
    /// GPU virtual-address alignment in bytes (`2 MiB` for VRAM, `4 KiB` for host).
    pub va_align: u64,
    /// Whether large VRAM BOs (`>= 2 MiB`) round up to `2 MiB` huge-page multiples.
    pub prefer_huge_pages: bool,
}

impl XeMemoryPolicy {
    /// Translate a vendor-agnostic [`MemoryClass`] into concrete per-generation Intel (`xe.ko`)
    /// `PAT_INDEX`, MOCS, placement, and huge-page alignment attributes.
    ///
    /// Arc A770 (`0x56a0`) hardware measurements on 49.5 MiB W4A16 weights + 7 MiB hot
    /// GQA/residual working set show `2 MiB` huge pages alone deliver `+11.9%` (`660.8 → 590.7 us`)
    /// and adding `PAT=3 (UC)` L3-bypass on `StreamingWeight` delivers an additional `+17.1%`
    /// (`590.7 → 504.3 us`, `265.1 GB/s`, `1.310x` combined) by protecting hot L3 state.
    #[must_use]
    pub const fn for_gen(gen: XeGen, class: MemoryClass) -> Self {
        let pat = gen.pat_table();
        match class {
            MemoryClass::StreamingWeight => Self {
                placement: XeBufferPlacement::Vram,
                pat_index: pat.uc,
                mocs_index: gen.mocs_uc(),
                va_align: VRAM_ALIGN_2MIB,
                prefer_huge_pages: true,
            },
            MemoryClass::L3ResidentState | MemoryClass::L3ResidentScratch => Self {
                placement: XeBufferPlacement::Vram,
                pat_index: pat.wb,
                mocs_index: gen.mocs_wb(),
                va_align: VRAM_ALIGN_2MIB,
                prefer_huge_pages: true,
            },
            MemoryClass::HostShared => Self {
                placement: XeBufferPlacement::System,
                pat_index: pat.wb,
                mocs_index: gen.mocs_wb(),
                va_align: PAGE_ALIGN_4K,
                prefer_huge_pages: false,
            },
        }
    }

    /// Encode `mocs_index` into the shifted hardware packet field (`index << 1`, encrypted=0).
    #[inline]
    #[must_use]
    pub const fn mocs_field(self) -> u32 {
        self.mocs_index << 1
    }
}

/// Compute aligned VRAM BO size: when `prefer_huge_pages` is `true`, `>= 2 MiB` requests
/// round to `2 MiB` huge pages; otherwise requests round to `max(min_page_size, 64 KiB)`.
pub fn compute_vram_bo_size_with_huge_pages(
    requested_bytes: usize,
    min_page_size: u32,
    prefer_huge_pages: bool,
) -> L0Result<u64> {
    if requested_bytes == 0 {
        return Err(L0Error::InvalidArgument(
            "buffer size must be greater than zero".into(),
        ));
    }
    let req = requested_bytes as u64;
    let page_align = u64::from(min_page_size).max(VRAM_MIN_PAGE_64K);
    if !page_align.is_power_of_two() {
        return Err(L0Error::InvalidArgument(format!(
            "VRAM min_page_size {page_align} is not a power of two"
        )));
    }
    let target_align = if prefer_huge_pages && req >= VRAM_ALIGN_2MIB {
        VRAM_ALIGN_2MIB.max(page_align)
    } else {
        page_align
    };
    align_up(req, target_align)
        .ok_or_else(|| L0Error::InvalidArgument("VRAM BO size alignment overflow".into()))
}

/// Compute aligned VRAM BO size with `2 MiB` huge-page promotion enabled for `>= 2 MiB` requests.
pub fn compute_vram_bo_size(requested_bytes: usize, min_page_size: u32) -> L0Result<u64> {
    compute_vram_bo_size_with_huge_pages(requested_bytes, min_page_size, true)
}

enum VaOwner {
    DeviceAllocator,
    Window(Arc<XeVaWindow>),
    /// VA is the CPU `mmap` address (`CPU VA == GPU VA`), owned by OS `mmap`/`munmap`.
    ExternalSvm,
}

/// Direct `xe.ko` GEM buffer object bound into the device's LR-mode VM.
///
/// Dropping an [`XeBuffer`] synchronously unbinds the GPU VA, unmaps any CPU mapping,
/// closes the GEM handle (`DRM_IOCTL_GEM_CLOSE`), frees the VA range (when bump-allocated),
/// and refunds the VRAM budget counter.
pub struct XeBuffer {
    device: Arc<XeDeviceInner>,
    va_owner: VaOwner,
    placement: XeBufferPlacement,
    pat_index: u16,
    handle: u32,
    gpu_va: u64,
    requested_size: usize,
    bo_size: u64,
    cpu_map: Option<NonNull<u8>>,
}

// SAFETY: `XeBuffer` exclusively owns its GEM handle, VA range, and optional mmap region.
unsafe impl Send for XeBuffer {}
// SAFETY: Shared references only read metadata/GPU VAs or expose immutable views of the mapping.
unsafe impl Sync for XeBuffer {}

impl XeBuffer {
    /// Allocate a buffer according to its vendor-agnostic semantic [`MemoryClass`].
    pub fn alloc_classified(
        device: &XeDevice,
        requested_bytes: usize,
        class: MemoryClass,
    ) -> L0Result<Self> {
        Self::alloc_classified_aligned(device, requested_bytes, class, PAGE_ALIGN_4K)
    }

    /// Allocate a buffer according to its vendor-agnostic semantic [`MemoryClass`], with a GPU VA
    /// aligned to at least `min_va_align` bytes (power of two).
    pub fn alloc_classified_aligned(
        device: &XeDevice,
        requested_bytes: usize,
        class: MemoryClass,
        min_va_align: u64,
    ) -> L0Result<Self> {
        let policy = XeMemoryPolicy::for_gen(device.info().gen, class);
        if min_va_align > policy.va_align && policy.placement == XeBufferPlacement::System {
            return Err(L0Error::InvalidArgument(format!(
                "host buffer alignment {min_va_align} exceeds {} B pages",
                policy.va_align
            )));
        }
        match policy.placement {
            XeBufferPlacement::Vram => Self::alloc_vram_with_options(
                device,
                requested_bytes,
                policy.pat_index,
                policy.va_align.max(min_va_align),
                policy.prefer_huge_pages,
                false,
            ),
            XeBufferPlacement::System => Self::alloc_host(device, requested_bytes),
        }
    }

    /// Allocate a 2 MiB VA-aligned VRAM buffer object bound with DG2 WB PAT index.
    pub fn alloc_vram(device: &XeDevice, requested_bytes: usize) -> L0Result<Self> {
        let pat_wb = device.info().pat().wb;
        Self::alloc_vram_with_options(
            device,
            requested_bytes,
            pat_wb,
            VRAM_ALIGN_2MIB,
            true,
            false,
        )
    }

    /// Allocate a 2 MiB VA-aligned CPU-visible VRAM buffer object and `mmap` it WC.
    pub fn alloc_vram_mappable(device: &XeDevice, requested_bytes: usize) -> L0Result<Self> {
        let pat_wb = device.info().pat().wb;
        Self::alloc_vram_with_options(device, requested_bytes, pat_wb, VRAM_ALIGN_2MIB, true, true)
    }

    /// Allocate a VRAM buffer object with explicit DG2 `pat_index`, GPU VA alignment,
    /// `2 MiB` huge-page promotion toggle, and optional CPU-visible WC `mmap`.
    pub fn alloc_vram_with_options(
        device: &XeDevice,
        requested_bytes: usize,
        pat_index: u16,
        va_align: u64,
        prefer_huge_pages: bool,
        cpu_visible_mmap: bool,
    ) -> L0Result<Self> {
        Self::alloc_vram_impl(
            device,
            None,
            requested_bytes,
            pat_index,
            va_align,
            prefer_huge_pages,
            cpu_visible_mmap,
        )
    }

    /// Allocate a CPU-visible WC-mapped VRAM BO whose GPU VA lies inside `window`
    /// (`64 KiB` aligned, DG2 WB PAT).
    pub fn alloc_vram_mappable_in_window(
        device: &XeDevice,
        window: &Arc<XeVaWindow>,
        requested_bytes: usize,
    ) -> L0Result<Self> {
        let pat_wb = device.info().pat().wb;
        Self::alloc_vram_impl(
            device,
            Some(window),
            requested_bytes,
            pat_wb,
            VRAM_MIN_PAGE_64K,
            false,
            true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Internal VRAM BO helper grouping DRM GEM/VM_BIND parameters"
    )]
    fn alloc_vram_impl(
        device: &XeDevice,
        va_window: Option<&Arc<XeVaWindow>>,
        requested_bytes: usize,
        pat_index: u16,
        va_align: u64,
        prefer_huge_pages: bool,
        cpu_visible_mmap: bool,
    ) -> L0Result<Self> {
        let inner = device.inner();
        let region = inner
            .info()
            .vram_region()
            .ok_or_else(|| L0Error::InvalidArgument("device has no VRAM memory region".into()))?;
        let bo_size = compute_vram_bo_size_with_huge_pages(
            requested_bytes,
            region.min_page_size,
            prefer_huge_pages,
        )?;
        let min_align = u64::from(region.min_page_size).max(VRAM_MIN_PAGE_64K);
        if !va_align.is_power_of_two() || va_align < min_align {
            return Err(L0Error::InvalidArgument(format!(
                "VRAM va_align {va_align} must be a power of two >= {min_align}"
            )));
        }
        let placement_mask = 1u32
            .checked_shl(u32::from(region.instance))
            .ok_or_else(|| L0Error::InvalidArgument("VRAM region instance out of range".into()))?;
        let flags = if cpu_visible_mmap {
            DRM_XE_GEM_CREATE_FLAG_NEEDS_VISIBLE_VRAM
        } else {
            0
        };

        let va_owner = match va_window {
            Some(window) => VaOwner::Window(Arc::clone(window)),
            None => VaOwner::DeviceAllocator,
        };
        inner.reserve_vram(bo_size)?;
        let res = create_and_bind_bo(
            Arc::clone(inner),
            va_owner,
            XeBufferPlacement::Vram,
            requested_bytes,
            bo_size,
            placement_mask,
            flags,
            DRM_XE_GEM_CPU_CACHING_WC,
            va_align,
            pat_index,
            cpu_visible_mmap,
        );
        if res.is_err() {
            inner.release_vram(bo_size);
        }
        res
    }

    /// Allocate a page-aligned coherent system RAM BO, `mmap` it WB, and bind into the GPU VM.
    pub fn alloc_host(device: &XeDevice, requested_bytes: usize) -> L0Result<Self> {
        if requested_bytes == 0 {
            return Err(L0Error::InvalidArgument(
                "host buffer size must be greater than zero".into(),
            ));
        }
        let inner = device.inner();
        let region = inner
            .info()
            .sysmem_region()
            .ok_or_else(|| L0Error::InvalidArgument("device has no SYSMEM memory region".into()))?;
        let page_align = u64::from(region.min_page_size).max(PAGE_ALIGN_4K);
        let bo_size = align_up(requested_bytes as u64, page_align)
            .ok_or_else(|| L0Error::InvalidArgument("host BO size alignment overflow".into()))?;
        let placement_mask = 1u32
            .checked_shl(u32::from(region.instance))
            .ok_or_else(|| {
                L0Error::InvalidArgument("SYSMEM region instance out of range".into())
            })?;
        let pat_index = inner.info().pat().wb;

        create_and_bind_bo(
            Arc::clone(inner),
            VaOwner::DeviceAllocator,
            XeBufferPlacement::System,
            requested_bytes,
            bo_size,
            placement_mask,
            0,
            DRM_XE_GEM_CPU_CACHING_WB,
            page_align,
            pat_index,
            true,
        )
    }

    /// Allocate a coherent host system RAM BO, `mmap` it WB, and bind it into the GPU VM at
    /// **`gpu_va == cpu_ptr as u64`** (preserving Level Zero host USM pointer identity for
    /// indirect-access kernels that dereference host addresses directly).
    pub fn alloc_host_svm(
        device: &XeDevice,
        requested_bytes: usize,
        min_align: u64,
    ) -> L0Result<Self> {
        if requested_bytes == 0 {
            return Err(L0Error::InvalidArgument(
                "host buffer size must be greater than zero".into(),
            ));
        }
        let inner = device.inner();
        let region = inner
            .info()
            .sysmem_region()
            .ok_or_else(|| L0Error::InvalidArgument("device has no SYSMEM memory region".into()))?;
        let page_align = u64::from(region.min_page_size).max(PAGE_ALIGN_4K);
        if min_align > page_align {
            return Err(L0Error::InvalidArgument(format!(
                "host SVM buffer alignment {min_align} exceeds {page_align} B OS pages"
            )));
        }
        let bo_size = align_up(requested_bytes as u64, page_align)
            .ok_or_else(|| L0Error::InvalidArgument("host BO size alignment overflow".into()))?;
        let placement_mask = 1u32
            .checked_shl(u32::from(region.instance))
            .ok_or_else(|| {
                L0Error::InvalidArgument("SYSMEM region instance out of range".into())
            })?;
        let pat_index = inner.info().pat().wb;
        let va_limit = canonical_va_limit(inner.info().va_bits)?;

        let mut create = DrmXeGemCreate {
            extensions: 0,
            size: bo_size,
            placement: placement_mask,
            flags: 0,
            vm_id: inner.vm_id(),
            handle: 0,
            cpu_caching: DRM_XE_GEM_CPU_CACHING_WB,
            pad: [0; 3],
            reserved: [0; 2],
        };
        // SAFETY: `inner.fd()` is an open DRM xe descriptor and `create` matches kernel ABI.
        unsafe { ioctl_retry(inner.fd(), DRM_IOCTL_XE_GEM_CREATE, &mut create) }?;
        let handle = create.handle;

        let cpu_ptr = match map_gem_handle(inner.fd(), handle, bo_size as usize) {
            Ok(ptr) => ptr,
            Err(err) => {
                close_gem_handle(inner.fd(), handle);
                return Err(err);
            }
        };
        let gpu_va = cpu_ptr.as_ptr() as u64;
        let end = gpu_va.checked_add(bo_size);
        let disjoint_from_bump =
            end.is_some_and(|e| e <= DEFAULT_VA_BASE) || gpu_va >= XE_BUMP_VA_LIMIT;
        if !gpu_va.is_multiple_of(page_align)
            || !disjoint_from_bump
            || end.is_none_or(|e| e > va_limit)
        {
            // SAFETY: `cpu_ptr` was just mapped and has no GPU binding or external references.
            let _ = unsafe { munmap_bo(cpu_ptr, bo_size as usize) };
            close_gem_handle(inner.fd(), handle);
            return Err(L0Error::InvalidArgument(format!(
                "host mmap VA 0x{gpu_va:x}..+0x{bo_size:x} cannot be SVM-bound in PPGTT \
                 (bump pool 0x{DEFAULT_VA_BASE:x}..0x{XE_BUMP_VA_LIMIT:x}, limit 0x{va_limit:x})"
            )));
        }

        let map_op = DrmXeVmBindOp::map_bo(handle, 0, gpu_va, bo_size, pat_index);
        if let Err(err) = inner.vm_bind_sync(map_op, DEFAULT_WAIT_TIMEOUT_NS) {
            // SAFETY: `cpu_ptr` was just mapped and `vm_bind_sync` failed.
            let _ = unsafe { munmap_bo(cpu_ptr, bo_size as usize) };
            close_gem_handle(inner.fd(), handle);
            return Err(err);
        }

        Ok(Self {
            device: Arc::clone(inner),
            va_owner: VaOwner::ExternalSvm,
            placement: XeBufferPlacement::System,
            pat_index,
            handle,
            gpu_va,
            requested_size: requested_bytes,
            bo_size,
            cpu_map: Some(cpu_ptr),
        })
    }

    /// Return the GPU virtual address bound in the device VM.
    #[must_use]
    pub const fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// Return the caller-requested byte size.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.requested_size
    }

    /// Return the aligned kernel BO size in bytes.
    #[must_use]
    pub const fn bo_size(&self) -> u64 {
        self.bo_size
    }

    /// Return the underlying GEM object handle.
    #[must_use]
    pub const fn handle(&self) -> u32 {
        self.handle
    }

    /// Return whether this buffer resides in VRAM or host SYSMEM.
    #[must_use]
    pub const fn placement(&self) -> XeBufferPlacement {
        self.placement
    }

    /// Packet generation of the device owning this buffer.
    #[must_use]
    pub(crate) fn gen(&self) -> XeGen {
        self.device.info().gen
    }

    /// Return the DG2 `PAT_INDEX` used when binding this buffer into the GPU VM.
    #[must_use]
    pub const fn pat_index(&self) -> u16 {
        self.pat_index
    }

    /// Return the raw CPU pointer if this buffer is `mmap`'d.
    #[must_use]
    pub const fn cpu_ptr(&self) -> Option<*mut u8> {
        match self.cpu_map {
            Some(ptr) => Some(ptr.as_ptr()),
            None => None,
        }
    }

    /// Borrow the CPU-mapped requested byte slice, if mapped.
    #[must_use]
    pub fn as_slice(&self) -> Option<&[u8]> {
        self.cpu_map.map(|ptr| {
            // SAFETY: `ptr` is a live `mmap` of `bo_size >= requested_size` bytes owned by `self`.
            unsafe { std::slice::from_raw_parts(ptr.as_ptr(), self.requested_size) }
        })
    }

    /// Mutably borrow the CPU-mapped requested byte slice, if mapped.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        self.cpu_map.map(|ptr| {
            // SAFETY: `&mut self` guarantees exclusive CPU access to the `mmap` region.
            unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), self.requested_size) }
        })
    }

    /// Copy `src` into the mapped buffer starting at `offset`.
    pub fn write_bytes(&mut self, offset: usize, src: &[u8]) -> L0Result<()> {
        let req_size = self.requested_size;
        let end = offset
            .checked_add(src.len())
            .ok_or_else(|| L0Error::InvalidArgument("write_bytes offset overflow".into()))?;
        let slice = self.as_mut_slice().ok_or_else(|| {
            L0Error::InvalidArgument("buffer is not CPU-mapped; use BCS copy".into())
        })?;
        let dst = slice.get_mut(offset..end).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "write_bytes range {offset}..{end} out of bounds for size {req_size}"
            ))
        })?;
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Copy little-endian command `dwords` into the mapped buffer starting at `offset`.
    pub(crate) fn write_dwords(&mut self, offset: usize, dwords: &[u32]) -> L0Result<()> {
        const _: () = assert!(
            cfg!(target_endian = "little"),
            "xe.ko GPUs consume LE dwords"
        );
        // SAFETY: `u32` has no padding, so the dword slice is a valid byte view of the same length.
        let bytes = unsafe {
            std::slice::from_raw_parts(dwords.as_ptr().cast::<u8>(), size_of_val(dwords))
        };
        self.write_bytes(offset, bytes)
    }

    /// Copy bytes out of the mapped buffer starting at `offset` into `dst`.
    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> L0Result<()> {
        let end = offset
            .checked_add(dst.len())
            .ok_or_else(|| L0Error::InvalidArgument("read_bytes offset overflow".into()))?;
        let slice = self.as_slice().ok_or_else(|| {
            L0Error::InvalidArgument("buffer is not CPU-mapped; use BCS copy".into())
        })?;
        let src = slice.get(offset..end).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "read_bytes range {offset}..{end} out of bounds for size {}",
                self.requested_size
            ))
        })?;
        dst.copy_from_slice(src);
        Ok(())
    }
}

impl Drop for XeBuffer {
    fn drop(&mut self) {
        // Unbind GPU PTEs *before* `munmap` so the OS cannot hand this VA to another `mmap`
        // while the GPU still holds a live mapping to it (critical for `ExternalSvm`).
        let unmap_op = DrmXeVmBindOp::unmap(self.gpu_va, self.bo_size);
        let _ = self.device.vm_bind_sync(unmap_op, DEFAULT_WAIT_TIMEOUT_NS);
        if let Some(ptr) = self.cpu_map.take() {
            // SAFETY: `ptr` was returned by `mmap_bo` for `self.bo_size` and no references remain.
            let _ = unsafe { munmap_bo(ptr, self.bo_size as usize) };
        }
        close_gem_handle(self.device.fd(), self.handle);
        free_va(&self.device, &self.va_owner, self.gpu_va, self.bo_size);
        if self.placement == XeBufferPlacement::Vram {
            self.device.release_vram(self.bo_size);
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal BO creation helper grouping DRM GEM/VM_BIND parameters"
)]
fn create_and_bind_bo(
    device: Arc<XeDeviceInner>,
    va_owner: VaOwner,
    placement: XeBufferPlacement,
    requested_size: usize,
    bo_size: u64,
    placement_mask: u32,
    flags: u32,
    cpu_caching: u16,
    va_align: u64,
    pat_index: u16,
    do_mmap: bool,
) -> L0Result<XeBuffer> {
    let mut create = DrmXeGemCreate {
        extensions: 0,
        size: bo_size,
        placement: placement_mask,
        flags,
        vm_id: device.vm_id(),
        handle: 0,
        cpu_caching,
        pad: [0; 3],
        reserved: [0; 2],
    };
    // SAFETY: `device.fd()` is an open DRM xe descriptor and `create` matches kernel ABI.
    unsafe { ioctl_retry(device.fd(), DRM_IOCTL_XE_GEM_CREATE, &mut create) }?;
    let handle = create.handle;

    let va = match &va_owner {
        VaOwner::Window(window) => window.alloc(bo_size, va_align),
        VaOwner::DeviceAllocator => device.alloc_va(bo_size, va_align),
        VaOwner::ExternalSvm => Err(L0Error::InvalidArgument(
            "ExternalSvm buffers must use alloc_host_svm".into(),
        )),
    };
    let gpu_va = match va {
        Ok(va) => va,
        Err(err) => {
            close_gem_handle(device.fd(), handle);
            return Err(err);
        }
    };

    let cpu_map = if do_mmap {
        match map_gem_handle(device.fd(), handle, bo_size as usize) {
            Ok(ptr) => Some(ptr),
            Err(err) => {
                free_va(&device, &va_owner, gpu_va, bo_size);
                close_gem_handle(device.fd(), handle);
                return Err(err);
            }
        }
    } else {
        None
    };

    let map_op = DrmXeVmBindOp::map_bo(handle, 0, gpu_va, bo_size, pat_index);
    if let Err(err) = device.vm_bind_sync(map_op, DEFAULT_WAIT_TIMEOUT_NS) {
        if let Some(ptr) = cpu_map {
            // SAFETY: `ptr` was just mapped and has no references.
            let _ = unsafe { munmap_bo(ptr, bo_size as usize) };
        }
        free_va(&device, &va_owner, gpu_va, bo_size);
        close_gem_handle(device.fd(), handle);
        return Err(err);
    }

    Ok(XeBuffer {
        device,
        va_owner,
        placement,
        pat_index,
        handle,
        gpu_va,
        requested_size,
        bo_size,
        cpu_map,
    })
}

fn free_va(device: &XeDeviceInner, owner: &VaOwner, addr: u64, size: u64) {
    match owner {
        VaOwner::Window(window) => window.free(addr, size),
        VaOwner::DeviceAllocator => device.free_va(addr, size),
        VaOwner::ExternalSvm => {}
    }
}

fn map_gem_handle(fd: std::os::fd::RawFd, handle: u32, length: usize) -> L0Result<NonNull<u8>> {
    let mut mmo = DrmXeGemMmapOffset {
        extensions: 0,
        handle,
        flags: 0,
        offset: 0,
        reserved: [0; 2],
    };
    // SAFETY: `fd` is open and `handle` is a live GEM handle owned by this process.
    unsafe { ioctl_retry(fd, DRM_IOCTL_XE_GEM_MMAP_OFFSET, &mut mmo) }?;
    Ok(mmap_bo(fd, length, mmo.offset)?)
}

fn close_gem_handle(fd: std::os::fd::RawFd, handle: u32) {
    let mut close = DrmGemClose { handle, pad: 0 };
    // SAFETY: `fd` is open and `handle` is a live GEM handle being released.
    let _ = unsafe { ioctl_retry(fd, DRM_IOCTL_GEM_CLOSE, &mut close) };
}

/// Lifetime-checked `DRM_XE_VM_BIND_OP_MAP_USERPTR` binding for page-aligned host memory.
///
/// The lifetime `'a` statically guarantees that the host backing slice outlives the GPU
/// page-table mapping; dropping the handle synchronously unbinds the VA range.
///
/// **Persistent-slab invariant**: Arc A770 measurements show per-transfer `VM_BIND` + unbind
/// costs `~17.55 ms` for 16 MiB (`0.25x` vs 2-copy staging), whereas a pre-bound persistent
/// `USERPTR` slab achieves `3.48 ms` (`1.26x`–`1.85x` over 2-copy staging, zero host `memcpy`).
/// Callers must allocate and bind `USERPTR` slabs persistently across transfers.
pub struct XeUserptrBinding<'a> {
    device: Arc<XeDeviceInner>,
    gpu_va: u64,
    byte_len: u64,
    _backing: PhantomData<&'a [u8]>,
}

impl<'a> XeUserptrBinding<'a> {
    /// Bind a page-aligned host byte slice read-only into the GPU VM.
    pub fn bind_readonly(device: &XeDevice, host: &'a [u8]) -> L0Result<Self> {
        Self::bind_inner(device, host.as_ptr() as u64, host.len(), true)
    }

    /// Bind a page-aligned mutable host byte slice read-write into the GPU VM.
    pub fn bind_readwrite(device: &XeDevice, host: &'a mut [u8]) -> L0Result<Self> {
        Self::bind_inner(device, host.as_ptr() as u64, host.len(), false)
    }

    fn bind_inner(device: &XeDevice, userptr: u64, len: usize, readonly: bool) -> L0Result<Self> {
        if len == 0
            || !userptr.is_multiple_of(PAGE_ALIGN_4K)
            || !(len as u64).is_multiple_of(PAGE_ALIGN_4K)
        {
            return Err(L0Error::InvalidArgument(format!(
                "USERPTR address 0x{userptr:x} and len {len} must be non-zero and 4 KiB aligned"
            )));
        }
        let inner = device.inner();
        let byte_len = len as u64;
        let gpu_va = inner.alloc_va(byte_len, PAGE_ALIGN_4K)?;
        let flags = if readonly {
            DRM_XE_VM_BIND_FLAG_READONLY
        } else {
            0
        };
        let op =
            DrmXeVmBindOp::map_userptr(userptr, gpu_va, byte_len, inner.info().pat().wb, flags);
        if let Err(err) = inner.vm_bind_sync(op, DEFAULT_WAIT_TIMEOUT_NS) {
            inner.free_va(gpu_va, byte_len);
            return Err(err);
        }
        Ok(Self {
            device: Arc::clone(inner),
            gpu_va,
            byte_len,
            _backing: PhantomData,
        })
    }

    /// GPU virtual address mapped to the host memory.
    #[must_use]
    pub const fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// Mapped byte length.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.byte_len
    }

    /// Returns `true` if mapped length is zero (always `false` for constructed bindings).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }
}

impl Drop for XeUserptrBinding<'_> {
    fn drop(&mut self) {
        let unmap = DrmXeVmBindOp::unmap(self.gpu_va, self.byte_len);
        let _ = self.device.vm_bind_sync(unmap, DEFAULT_WAIT_TIMEOUT_NS);
        self.device.free_va(self.gpu_va, self.byte_len);
    }
}

/// 4 KiB-aligned, page-faulted host byte buffer suitable for `O_DIRECT` + `io_uring`
/// and `DRM_XE_VM_BIND_OP_MAP_USERPTR` zero-copy GPU bindings.
pub struct PageAlignedBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `PageAlignedBuffer` exclusively owns its heap allocation.
unsafe impl Send for PageAlignedBuffer {}
// SAFETY: Shared references only allow immutable byte reads.
unsafe impl Sync for PageAlignedBuffer {}

impl PageAlignedBuffer {
    /// Allocate a zero-filled `4 KiB`-aligned host buffer whose length is a non-zero
    /// multiple of `4096` bytes.
    pub fn alloc_zeroed(byte_len: usize) -> L0Result<Self> {
        let align = PAGE_ALIGN_4K as usize;
        if byte_len == 0 || !byte_len.is_multiple_of(align) {
            return Err(L0Error::InvalidArgument(format!(
                "PageAlignedBuffer length {byte_len} must be a non-zero multiple of {align}"
            )));
        }
        let layout = Layout::from_size_align(byte_len, align)
            .map_err(|e| L0Error::InvalidArgument(format!("invalid aligned layout: {e}")))?;
        // SAFETY: `layout` has non-zero size and power-of-two alignment `4096`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "failed to allocate {byte_len} B aligned host buffer"
            ))
        })?;
        let mut buf = Self { ptr, layout };
        // Fault every 4 KiB page explicitly so physical RAM pages are resident before
        // `DRM_XE_VM_BIND_OP_MAP_USERPTR` or `O_DIRECT` pins them.
        for page_off in (0..byte_len).step_by(align) {
            buf.as_mut()[page_off] = 0;
        }
        Ok(buf)
    }

    /// Buffer length in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.layout.size()
    }

    /// Always `false` because empty allocations are rejected.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.layout.size() == 0
    }
}

impl Deref for PageAlignedBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.layout.size()` initialized bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl DerefMut for PageAlignedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive mutable access to the owned allocation.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for PageAlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated via `alloc_zeroed(self.layout)` and no aliases remain.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Self-owning `4 KiB`-aligned persistent host slab bound into the GPU VM via
/// `DRM_XE_VM_BIND_OP_MAP_USERPTR` (`PAT=WB`, 1-way coherent).
///
/// Designed as a long-lived pre-bound DMA ring/slab (Arc A770 hardware benchmarks show
/// one-shot bind+drop costs `~17.55 ms` per 16 MiB transfer vs `3.48 ms` steady-state
/// when reused across `io_uring O_DIRECT → BCS DMA` transfers).
///
/// Enforces strict drop ordering: the GPU VA is synchronously unbound via `VM_BIND(UNMAP)`
/// *before* the backing [`PageAlignedBuffer`] is deallocated, preventing dangling GPU PTEs.
pub struct XeUserptrBuffer {
    device: Arc<XeDeviceInner>,
    gpu_va: u64,
    backing: PageAlignedBuffer,
}

// SAFETY: `XeUserptrBuffer` exclusively owns both the host allocation and its GPU VA mapping.
unsafe impl Send for XeUserptrBuffer {}

impl XeUserptrBuffer {
    /// Allocate a `4 KiB`-aligned host buffer and bind it read-only into the GPU VM via `USERPTR`.
    pub fn alloc_and_bind(device: &XeDevice, byte_len: usize, readonly: bool) -> L0Result<Self> {
        let backing = PageAlignedBuffer::alloc_zeroed(byte_len)?;
        let inner = device.inner();
        let len_u64 = byte_len as u64;
        let gpu_va = inner.alloc_va(len_u64, PAGE_ALIGN_4K)?;
        let flags = if readonly {
            DRM_XE_VM_BIND_FLAG_READONLY
        } else {
            0
        };
        let op = DrmXeVmBindOp::map_userptr(
            backing.as_ptr() as u64,
            gpu_va,
            len_u64,
            inner.info().pat().wb,
            flags,
        );
        if let Err(err) = inner.vm_bind_sync(op, DEFAULT_WAIT_TIMEOUT_NS) {
            inner.free_va(gpu_va, len_u64);
            return Err(err);
        }
        Ok(Self {
            device: Arc::clone(inner),
            gpu_va,
            backing,
        })
    }

    /// Bound GPU virtual address mapped to the host buffer.
    #[must_use]
    pub const fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// Byte length of the mapped host buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.backing.len()
    }

    /// Always `false` for constructed buffers.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.backing.is_empty()
    }

    /// Borrow the underlying host byte slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.backing
    }

    /// Mutably borrow the underlying `4 KiB`-aligned host byte slice (e.g. as an `O_DIRECT`
    /// + `io_uring` DMA target while no GPU command is concurrently accessing this buffer).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.backing
    }
}

impl Drop for XeUserptrBuffer {
    fn drop(&mut self) {
        let len_u64 = self.backing.len() as u64;
        let unmap = DrmXeVmBindOp::unmap(self.gpu_va, len_u64);
        let _ = self.device.vm_bind_sync(unmap, DEFAULT_WAIT_TIMEOUT_NS);
        self.device.free_va(self.gpu_va, len_u64);
        // `self.backing` is dropped *after* this `Drop::drop` body returns, guaranteeing
        // GPU page-table unbind completes strictly before host deallocation.
    }
}

#[cfg(test)]
mod tests {
    use super::super::device::XePatTable;
    use super::super::uapi::{DG2_MOCS_UC_NON_COH, DG2_MOCS_WB};
    use super::*;

    #[test]
    fn vram_bo_size_rounds_to_page_or_2mib_hugepage() {
        assert_eq!(
            compute_vram_bo_size(1, 65536).expect("small"),
            VRAM_MIN_PAGE_64K
        );
        assert_eq!(
            compute_vram_bo_size(65536, 4096).expect("64k"),
            VRAM_MIN_PAGE_64K
        );
        assert_eq!(
            compute_vram_bo_size(VRAM_ALIGN_2MIB as usize, 65536).expect("2m"),
            VRAM_ALIGN_2MIB
        );
        assert_eq!(
            compute_vram_bo_size(VRAM_ALIGN_2MIB as usize + 1, 65536).expect("4m"),
            2 * VRAM_ALIGN_2MIB
        );
        assert_eq!(
            compute_vram_bo_size_with_huge_pages(VRAM_ALIGN_2MIB as usize + 1, 65536, false)
                .expect("64k non-huge"),
            VRAM_ALIGN_2MIB + VRAM_MIN_PAGE_64K
        );
        assert!(compute_vram_bo_size(0, 65536).is_err());
    }

    #[test]
    fn memory_class_maps_all_four_variants_to_dg2_pat_mocs_and_alignment() {
        let pat = XePatTable::dg2();

        let weight = XeMemoryPolicy::for_gen(XeGen::Gen125, MemoryClass::StreamingWeight);
        assert_eq!(weight.placement, XeBufferPlacement::Vram);
        assert_eq!(weight.pat_index, pat.uc);
        assert_eq!(weight.mocs_index, DG2_MOCS_UC_NON_COH);
        assert_eq!(weight.mocs_field(), DG2_MOCS_UC_NON_COH << 1);
        assert_eq!(weight.va_align, VRAM_ALIGN_2MIB);
        assert!(weight.prefer_huge_pages);

        let state = XeMemoryPolicy::for_gen(XeGen::Gen125, MemoryClass::L3ResidentState);
        assert_eq!(state.placement, XeBufferPlacement::Vram);
        assert_eq!(state.pat_index, pat.wb);
        assert_eq!(state.mocs_index, DG2_MOCS_WB);
        assert_eq!(state.mocs_field(), DG2_MOCS_WB << 1);
        assert_eq!(state.va_align, VRAM_ALIGN_2MIB);
        assert!(state.prefer_huge_pages);

        let scratch = XeMemoryPolicy::for_gen(XeGen::Gen125, MemoryClass::L3ResidentScratch);
        assert_eq!(scratch, state);

        let host = XeMemoryPolicy::for_gen(XeGen::Gen125, MemoryClass::HostShared);
        assert_eq!(host.placement, XeBufferPlacement::System);
        assert_eq!(host.pat_index, pat.wb);
        assert_eq!(host.mocs_index, DG2_MOCS_WB);
        assert_eq!(host.va_align, PAGE_ALIGN_4K);
        assert!(!host.prefer_huge_pages);
    }

    #[test]
    fn page_aligned_buffer_enforces_4k_alignment_and_zero_init() {
        let mut buf = PageAlignedBuffer::alloc_zeroed(8192).expect("alloc 8k");
        assert_eq!(buf.len(), 8192);
        assert!(!buf.is_empty());
        assert_eq!((buf.as_ptr() as usize) % (PAGE_ALIGN_4K as usize), 0);
        assert_eq!(buf[0], 0);
        assert_eq!(buf[8191], 0);
        buf[4096] = 0xAB;
        assert_eq!(buf[4096], 0xAB);

        assert!(PageAlignedBuffer::alloc_zeroed(0).is_err());
        assert!(PageAlignedBuffer::alloc_zeroed(4097).is_err());
    }
}
