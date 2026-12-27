//! Direct Linux `xe.ko` DRM UAPI backend for Intel Arc GPUs (zero Level Zero UMD).
//!
//! This module bypasses `libze_loader.so.1` and `libze_intel_gpu.so.1` by speaking
//! directly to `/dev/dri/renderD*` via pure-Rust Linux 7.0 `xe` ioctls:
//! - [`uapi`]: `#[repr(C)]` DRM/Xe UAPI structs, ioctl numbers, and syscall wrappers.
//! - [`device`]: Render-node discovery, `DEVICE_QUERY`, LR-mode VM, CCS/BCS exec queues,
//!   and `WAIT_USER_FENCE` synchronization.
//! - [`mem`]: 2 MiB VA-aligned VRAM BOs, mapped coherent host BOs, `USERPTR` bindings,
//!   deterministic 48-bit PPGTT VA allocation, and strict VRAM budget enforcement.

pub mod device;
pub mod mem;
pub mod uapi;

pub use device::{
    GpuVaAllocator, XeDevice, XeDeviceInfo, XePatTable, DEFAULT_RENDER_NODE, DEFAULT_VA_BASE,
    DEFAULT_VRAM_BUDGET_BYTES, DEFAULT_WAIT_TIMEOUT_NS, PAGE_ALIGN_4K, VRAM_ALIGN_2MIB,
};
pub use mem::{XeBuffer, XeBufferPlacement, XeUserptrBinding};
