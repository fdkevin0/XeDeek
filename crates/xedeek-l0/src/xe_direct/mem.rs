//! Direct `xe.ko` GPU virtual address allocator, VRAM/Host BO management, and `USERPTR` bindings.

use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::error::{L0Error, L0Result};

use super::device::{
    align_up, XeDevice, XeDeviceInner, DEFAULT_WAIT_TIMEOUT_NS, PAGE_ALIGN_4K, VRAM_ALIGN_2MIB,
    VRAM_MIN_PAGE_64K,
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

/// Compute aligned VRAM BO size: `>= 2 MiB` requests round to `2 MiB` hugepages;
/// smaller requests round to `max(min_page_size, 64 KiB)` to stay lean inside the 96 MiB cap.
pub fn compute_vram_bo_size(requested_bytes: usize, min_page_size: u32) -> L0Result<u64> {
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
    let target_align = if req >= VRAM_ALIGN_2MIB {
        VRAM_ALIGN_2MIB.max(page_align)
    } else {
        page_align
    };
    align_up(req, target_align)
        .ok_or_else(|| L0Error::InvalidArgument("VRAM BO size alignment overflow".into()))
}

/// Direct `xe.ko` GEM buffer object bound into the device's LR-mode VM.
///
/// Dropping an [`XeBuffer`] unmaps any CPU mapping, synchronously unbinds the GPU VA,
/// closes the GEM handle (`DRM_IOCTL_GEM_CLOSE`), frees the VA range, and refunds the
/// VRAM budget counter.
pub struct XeBuffer {
    device: Arc<XeDeviceInner>,
    placement: XeBufferPlacement,
    handle: u32,
    gpu_va: u64,
    requested_size: usize,
    bo_size: u64,
    cpu_map: Option<NonNull<u8>>,
}

// SAFETY: `XeBuffer` exclusively owns its GEM handle, VA range, and optional mmap region.
unsafe impl Send for XeBuffer {}

impl XeBuffer {
    /// Allocate a 2 MiB VA-aligned VRAM buffer object bound with DG2 WB PAT index.
    pub fn alloc_vram(device: &XeDevice, requested_bytes: usize) -> L0Result<Self> {
        Self::alloc_vram_inner(device, requested_bytes, false)
    }

    /// Allocate a 2 MiB VA-aligned CPU-visible VRAM buffer object and `mmap` it WC.
    pub fn alloc_vram_mappable(device: &XeDevice, requested_bytes: usize) -> L0Result<Self> {
        Self::alloc_vram_inner(device, requested_bytes, true)
    }

    fn alloc_vram_inner(
        device: &XeDevice,
        requested_bytes: usize,
        cpu_visible_mmap: bool,
    ) -> L0Result<Self> {
        let inner = device.inner();
        let region = inner
            .info()
            .vram_region()
            .ok_or_else(|| L0Error::InvalidArgument("device has no VRAM memory region".into()))?;
        let bo_size = compute_vram_bo_size(requested_bytes, region.min_page_size)?;
        let placement_mask = 1u32
            .checked_shl(u32::from(region.instance))
            .ok_or_else(|| L0Error::InvalidArgument("VRAM region instance out of range".into()))?;
        let flags = if cpu_visible_mmap {
            DRM_XE_GEM_CREATE_FLAG_NEEDS_VISIBLE_VRAM
        } else {
            0
        };
        let pat_index = inner.info().pat.wb;

        inner.reserve_vram(bo_size)?;
        let res = create_and_bind_bo(
            Arc::clone(inner),
            XeBufferPlacement::Vram,
            requested_bytes,
            bo_size,
            placement_mask,
            flags,
            DRM_XE_GEM_CPU_CACHING_WC,
            VRAM_ALIGN_2MIB,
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
        let pat_index = inner.info().pat.wb;

        create_and_bind_bo(
            Arc::clone(inner),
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
        if let Some(ptr) = self.cpu_map.take() {
            // SAFETY: `ptr` was returned by `mmap_bo` for `self.bo_size` and no references remain.
            let _ = unsafe { munmap_bo(ptr, self.bo_size as usize) };
        }
        let unmap_op = DrmXeVmBindOp::unmap(self.gpu_va, self.bo_size);
        let _ = self.device.vm_bind_sync(unmap_op, DEFAULT_WAIT_TIMEOUT_NS);
        close_gem_handle(self.device.fd(), self.handle);
        self.device.free_va(self.gpu_va, self.bo_size);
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

    let gpu_va = match device.alloc_va(bo_size, va_align) {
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
                device.free_va(gpu_va, bo_size);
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
        device.free_va(gpu_va, bo_size);
        close_gem_handle(device.fd(), handle);
        return Err(err);
    }

    Ok(XeBuffer {
        device,
        placement,
        handle,
        gpu_va,
        requested_size,
        bo_size,
        cpu_map,
    })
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
        let op = DrmXeVmBindOp::map_userptr(userptr, gpu_va, byte_len, inner.info().pat.wb, flags);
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

#[cfg(test)]
mod tests {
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
        assert!(compute_vram_bo_size(0, 65536).is_err());
    }
}
