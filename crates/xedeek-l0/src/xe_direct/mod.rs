//! Direct Linux `xe.ko` DRM UAPI backend for Intel Arc GPUs (zero Level Zero UMD).
//!
//! This module bypasses `libze_loader.so.1` and `libze_intel_gpu.so.1` by speaking
//! directly to `/dev/dri/renderD*` via pure-Rust Linux 7.0 `xe` ioctls and
//! `@generated` Mesa `gen125.xml` / `xe2.xml` hardware packets selected per [`XeGen`]:
//! - [`uapi`]: `#[repr(C)]` DRM/Xe UAPI structs, ioctl numbers, and syscall wrappers.
//! - [`device`]: Render-node discovery, `DEVICE_QUERY`, [`XeGen`] PAT/MOCS selection, LR-mode
//!   VM, CCS/BCS exec queues, deterministic 48-bit PPGTT VA allocation, and `WAIT_USER_FENCE`.
//! - [`mem`]: 2 MiB VA-aligned VRAM BOs, mapped coherent host BOs, `USERPTR` bindings,
//!   and strict VRAM budget enforcement (`<= 96 MiB` default).
//! - [`packets_gen`]: `@generated` Gen12.5 (`DG2` / Alchemist) command packet encoders.
//! - [`packets_gen20`]: `@generated` Xe2 (`BMG` / Battlemage) command packet encoders.
//! - [`heap`]: Bulk `.zebin` `.text.<kernel>` resident VRAM Instruction Heap loader.
//! - [`dispatch`]: Streaming batch buffer ring and synchronous CCS/BCS dispatcher.
//! - `backend` / `stream` / `sync`: the `L0Context` `XeDirect` backend (instruction window,
//!   in-order CCS/BCS command streams, and event slots) behind the public `xedeek-l0` handles.

pub(crate) mod backend;
pub mod device;
pub mod direct_io;
pub mod dispatch;
pub mod heap;
pub mod interlock;
pub mod mem;
/// `@generated` Gen12.5 (`DG2` / Alchemist) hardware command packet encoders from Mesa `gen125.xml`.
#[allow(
    missing_docs,
    reason = "Generated hardware packet definitions from MIT Mesa gen125.xml"
)]
pub mod packets_gen;
/// `@generated` Xe2 (`BMG` / Battlemage) hardware command packet encoders from Mesa `xe2.xml`.
#[allow(
    missing_docs,
    reason = "Generated hardware packet definitions from MIT Mesa xe2.xml"
)]
pub mod packets_gen20;
pub mod prebaked;
pub mod ring;
pub(crate) mod stream;
pub(crate) mod sync;
pub mod uapi;

pub use device::{
    GpuVaAllocator, XeDevice, XeDeviceInfo, XeGen, XePatTable, XeVaWindow, DEFAULT_RENDER_NODE,
    DEFAULT_VA_BASE, DEFAULT_VRAM_BUDGET_BYTES, DEFAULT_WAIT_TIMEOUT_NS, PAGE_ALIGN_4K,
    VRAM_ALIGN_2MIB,
};
pub use direct_io::{open_o_direct_read, write_o_direct_file, IoUringDirectReader};
pub use dispatch::{PackedDispatchPayload, XeDispatcher, XeKernelArg};
pub use heap::{
    stage_zebin_blobs, InstructionHeap, LoadedKernel, StagedInstructionHeap, INSTRUCTION_ALIGN,
    INSTRUCTION_TAIL_PAD,
};
pub use interlock::{
    encode_vram_semaphore_wait, encode_vram_signal_bcs, encode_vram_signal_ccs, XeAsyncBatch,
    XeVramTimeline,
};
pub use mem::{
    PageAlignedBuffer, XeBuffer, XeBufferPlacement, XeMemoryPolicy, XeUserptrBinding,
    XeUserptrBuffer,
};
pub use prebaked::{RelativePatchField, XePatchSlot, XePrebakedBatch, XePrebakedBuilder};
pub use ring::{
    encode_ring_ccs_preamble, encode_ring_park_slot, encode_ring_slot_tail, parse_idle_park_ms,
    parse_ring_enabled, ring_next_slot, ring_slot_cmd_offset, ring_slot_ioh_offset,
    ring_slot_stage_offset, VramDoorbellAddr, XePersistentRing, RING_BO_BYTES, RING_IOH_RESERVED,
    RING_PARK_DWORDS, RING_PREFETCH_NOOP_DWORDS, RING_SLOTS, RING_SLOT_BYTES, RING_SLOT_CMD_BYTES,
    RING_SLOT_CMD_DWORDS, RING_SLOT_IOH_BYTES, RING_SLOT_STAGE_BYTES, RING_TAIL_DWORDS,
};
