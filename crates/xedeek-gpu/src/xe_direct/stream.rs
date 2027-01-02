//! In-order direct `xe.ko` command stream backing `ImmediateList` and `CommandQueue`.
//!
//! Commands are encoded into the open batch of a ring of CPU-visible WC VRAM slots
//! (`[IOH | commands]`), each submitted with one `DRM_IOCTL_XE_EXEC`. Kernels run on a
//! dedicated CCS exec queue; copies and fills run on a dedicated BCS exec queue. Ordering
//! between the two engines uses a per-stream VRAM timeline: every batch ends by writing its
//! stream sequence, and a batch following one on the other engine starts with
//! `MI_SEMAPHORE_WAIT` on it.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{L0Error, L0Result};

use super::backend::{
    CcsCopyKernelSlot, XeBackend, XeCoherenceState, XeModuleImage, ZERO_CHUNK_BYTES,
};
use super::device::{XeDevice, XeGen, XE_BUMP_VA_LIMIT};
use super::dispatch::{
    encode_bcs_blits, encode_ccs_batch_preamble, encode_ccs_mode_switch,
    encode_compute_walker_with_post_sync, encode_fence_and_end, is_fused_eu_disabled_for_dpas,
    pack_kernel_payload, CcsCachePolicy, CcsMode, WalkerPostSync, XeFencePage, XeKernelArg,
};
use super::heap::LoadedKernel;
use super::mem::{XeBuffer, XeBufferPlacement};
use super::packets_gen::{MiBatchBufferStart, MiFlushDw, PipeControl};
use super::prebaked::{encode_inline_write_ccs, encode_mem_copy_ccs, encode_zero_fill_ccs};
use super::ring::{
    persistent_ring_enabled, ring_slot_ioh_offset, ring_slot_stage_offset, XePersistentRing,
    RING_SLOT_CMD_DWORDS, RING_SLOT_IOH_BYTES, RING_SLOT_STAGE_BYTES, RING_TAIL_DWORDS,
};
use super::sync::{
    encode_ccs_full_flush, encode_ccs_signal_stores_posted, encode_ccs_sysmem_read_invalidate,
    encode_ccs_vram_signal_store, encode_signal, encode_signal_stores, encode_timestamp,
    encode_wait, XeEngine, XeSignal, XeWait, TS_END_DELTA, XE_HOST_WAIT_TIMEOUT_NS,
};
use super::uapi::{DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT, DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY};

/// Bytes per batch slot (`[0, IOH_REGION_BYTES)` IOH, remainder commands).
const SLOT_BYTES: usize = 2 * 1024 * 1024;
const IOH_REGION_BYTES: usize = 1024 * 1024;
const CMD_REGION_DWORDS: usize = (SLOT_BYTES - IOH_REGION_BYTES) / 4;
/// Ring depth; a slot is reused only after its previous batch retired.
const MAX_SLOTS: usize = 4;
/// DWords reserved per batch for the handoff store, LLC flush, fence, and batch end.
const TAIL_RESERVE_DWORDS: usize = 64;
/// Worst-case DWords for one launch (preamble + mode switch + walker + sync + timestamps).
const LAUNCH_DWORDS: usize = 160;
/// Worst-case DWords for one wait (Xe2 5-DW `MI_SEMAPHORE_WAIT` + 6-DW cache invalidation).
const WAIT_DWORDS: usize = 11;
/// Worst-case DWords for one signal (timestamp + flush + two stores).
const SIGNAL_DWORDS: usize = 32;
/// First IOH bytes stay zero so every `IndirectDataStartAddress` is non-zero.
const IOH_RESERVED: usize = 64;
/// Bytes zero-filled per fill batch so a fill never overflows one command region.
const FILL_BYTES_PER_BATCH: usize = 1024 * ZERO_CHUNK_BYTES;
/// Upper bound of `XY_BLOCK_COPY_BLT` packets per 2 MiB block (aligned body + unaligned tails).
const BLITS_PER_CHUNK: usize = 3;
/// `XY_BLOCK_COPY_BLT` DWords.
const BLIT_DWORDS: usize = 22;
/// Tiny 4B-aligned fills (`< 256 B`) stay inline via `MI_STORE_DATA_IMM`; aligned `>= 256 B` fills
/// replicate `zero_chunk` via the 256B-streaming ESIMD copy kernel on CCS.
pub(crate) const INLINE_CCS_FILL_MAX_BYTES: usize = 256;
/// Tiny 4B-aligned H2D writes (`<= 256 B`) stay inline via `MI_STORE_DATA_IMM`.
const INLINE_CCS_H2D_MAX_BYTES: usize = 256;
/// Chunked staged H2D cap (`64 KiB`, in `<= 16 KiB` ring-slot pieces) absorbing per-token
/// `16 KiB` embedding and `<= 4 KiB` cold-MoE H2D writes with zero Host SYSMEM `flush_llc`.
const STAGED_CCS_H2D_CHUNKED_MAX_BYTES: usize = 64 * 1024;
/// IOH reservation for `CaptureAuxSlice` launch inside staged H2D (covers Gen12.5 320 B & Xe2 576 B).
const STAGED_CCS_H2D_IOH_RESERVE: usize = 1024;
/// Tiny 4B-aligned D2H/D2D copies (and `< 256 B` tails after CCS kernel copy) use
/// `MI_COPY_MEM_MEM` on CCS; larger aligned copies use the 256B-streaming ESIMD copy kernel.
const INLINE_CCS_COPY_MAX_BYTES: usize = 256;
/// Maximum 4B-aligned D2H transfer routed through `launch_xe_copy_d2h_uc` (L1/L2 uncached
/// LSC stores directly to coherent PCIe Host SYSMEM, avoiding both serial `MI_COPY_MEM_MEM`
/// and 16 MiB L3 `flush_llc`). Larger D2H transfers (e.g. `2-8 MiB` LBL chunks) stay on
/// L3 write-combining `CaptureAuxSlice` (~12 GB/s vs ~1 GB/s uncached `st.uc`).
pub(crate) const CCS_D2H_UC_MAX_BYTES: usize = 16 * 1024;
/// DWords copied per hardware thread in `launch_xe_copy_d2h_uc` (`64 DW = 256 B`).
const CCS_D2H_UC_DWORDS_PER_THREAD: usize = 64;
/// Work-group size (`kLocal = 8`) for `launch_xe_copy_d2h_uc`.
const CCS_D2H_UC_LOCAL_SIZE: u32 = 8;
/// Bytes per `CaptureAuxSlice` 128-half LSC block chunk (`128 * 2 = 256 B`).
const CCS_COPY_CHUNK_BYTES: usize = 256;
/// Row width in chunks (`512 * 256 B = 128 KiB` per 2D row) so 256 MiB fits in `2048` Y-groups.
const CCS_COPY_ROW_CHUNKS: usize = 512;
/// Bounded userspace spin before falling back to `DRM_IOCTL_XE_WAIT_USER_FENCE`.
const STREAM_SPIN_BUDGET: Duration = Duration::from_millis(2);

/// Returns `true` when an explicit VRAM semaphore wait guarantees CCS already flushed L3 to GDDR6,
/// allowing BCS to open without host-side CCS persistent-ring parking.
#[inline]
pub(crate) fn bcs_wait_skips_ccs_park(wait: &[XeWait]) -> bool {
    wait.iter().any(|w| w.ccs_flushed_l3)
}

/// Returns `true` when a BCS copy writes into device VRAM (requiring CCS cache invalidation on
/// subsequent CCS reads). Pure D2H copies (`Vram -> System`) leave VRAM untouched.
#[inline]
pub(crate) const fn bcs_copy_writes_vram(dst: XeBufferPlacement) -> bool {
    matches!(dst, XeBufferPlacement::Vram)
}

/// Compute `(group_size, group_count, n_dwords)` for `launch_xe_copy_d2h_uc`, returning `None`
/// unless the copy is a 4B-aligned `4 B..=16 KiB` VRAM->System transfer on CCS.
pub(crate) fn plan_ccs_d2h_uc_copy(
    on_ccs: bool,
    src: (u64, XeBufferPlacement),
    dst: (u64, XeBufferPlacement),
    len: usize,
) -> Option<([u32; 3], [u32; 3], i32)> {
    if !on_ccs
        || src.1 != XeBufferPlacement::Vram
        || dst.1 != XeBufferPlacement::System
        || len == 0
        || len > CCS_D2H_UC_MAX_BYTES
        || !src.0.is_multiple_of(4)
        || !dst.0.is_multiple_of(4)
        || !len.is_multiple_of(4)
    {
        return None;
    }
    let n_dwords = (len / 4) as i32;
    let total_threads = (len / 4).div_ceil(CCS_D2H_UC_DWORDS_PER_THREAD);
    let groups = total_threads.div_ceil(CCS_D2H_UC_LOCAL_SIZE as usize) as u32;
    Some(([CCS_D2H_UC_LOCAL_SIZE, 1, 1], [groups, 1, 1], n_dwords))
}

struct EngineQueue {
    device: XeDevice,
    queue_id: u32,
    fence: XeFencePage,
    ring: Option<Arc<XePersistentRing>>,
    last_seq: u64,
}

impl EngineQueue {
    fn create(
        device: &XeDevice,
        engine: XeEngine,
        use_ring: bool,
        coherence: &XeCoherenceState,
    ) -> L0Result<Self> {
        let info = device.info();
        let instance = match engine {
            XeEngine::Ccs => info.compute_engines().first().copied(),
            XeEngine::Bcs => info.copy_engines().first().copied(),
        }
        .ok_or_else(|| L0Error::InvalidArgument(format!("device has no {engine:?} engine")))?;
        let flags = if info.config_flags & DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY != 0 {
            DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT
        } else {
            0
        };
        let queue_id = device.create_exec_queue(&[instance], flags)?;
        let fence = match XeFencePage::new(device) {
            Ok(fence) => fence,
            Err(err) => {
                let _ = device.destroy_exec_queue(queue_id);
                return Err(err);
            }
        };
        let ring = if use_ring && engine == XeEngine::Ccs {
            match XePersistentRing::new(device, queue_id) {
                Ok(ring) => {
                    let arc = Arc::new(ring);
                    coherence.register_ccs_ring(&arc);
                    Some(arc)
                }
                Err(err) => {
                    let _ = device.destroy_exec_queue(queue_id);
                    return Err(err);
                }
            }
        } else {
            None
        };
        Ok(Self {
            device: device.clone(),
            queue_id,
            fence,
            ring,
            last_seq: 0,
        })
    }

    fn wait(&self, seq: u64) -> L0Result<()> {
        if let Some(ring) = &self.ring {
            return ring.wait_seq(seq);
        }
        if seq == 0 {
            return Ok(());
        }
        let start = Instant::now();
        loop {
            if self.fence.completed_seq() >= seq {
                return Ok(());
            }
            if start.elapsed() >= STREAM_SPIN_BUDGET {
                break;
            }
            std::hint::spin_loop();
        }
        self.fence
            .wait(&self.device, self.queue_id, seq, XE_HOST_WAIT_TIMEOUT_NS)
    }

    fn is_completed(&self, seq: u64) -> bool {
        self.ring.as_deref().map_or_else(
            || self.fence.completed_seq(),
            XePersistentRing::completed_seq,
        ) >= seq
    }

    fn wait_idle(&self) -> L0Result<()> {
        if let Some(ring) = &self.ring {
            ring.wait_idle()
        } else {
            self.wait(self.last_seq)
        }
    }

    fn park(&self) -> L0Result<()> {
        if let Some(ring) = &self.ring {
            ring.park()
        } else {
            Ok(())
        }
    }

    fn park_count(&self) -> u64 {
        self.ring.as_deref().map_or(0, XePersistentRing::park_count)
    }

    fn begin_ring_slot(&self) -> L0Result<(usize, u64)> {
        let ring = self
            .ring
            .as_ref()
            .ok_or_else(|| L0Error::InvalidArgument("CCS persistent ring missing".into()))?;
        Ok((ring.begin_slot()?, ring.ring_ioh_base_va()))
    }

    fn submit_ring_slot(
        &mut self,
        slot: usize,
        ioh: &[u8],
        h2d_stage: &[u8],
        cmd: &mut Vec<u32>,
        flush_dc: bool,
        coherence: &XeCoherenceState,
    ) -> L0Result<()> {
        let ring = self.ring.as_ref().ok_or_else(|| {
            L0Error::InvalidArgument("CCS persistent ring not initialized".into())
        })?;
        if !ring.is_armed() {
            coherence.park_other_idle_ccs_rings(ring)?;
        }
        let seq = ring.submit_slot_with_options(slot, ioh, h2d_stage, cmd, flush_dc)?;
        self.last_seq = seq;
        Ok(())
    }

    fn submit_slot(
        &mut self,
        slot: &mut BatchSlot,
        engine: XeEngine,
        ioh: &[u8],
        cmd: &mut Vec<u32>,
    ) -> L0Result<()> {
        let seq = self.fence.next_seq();
        encode_fence_and_end(self.fence.batch_fence_gpu_va(), seq, cmd);
        slot.bo.write_bytes(0, ioh)?;
        slot.bo.write_dwords(IOH_REGION_BYTES, cmd)?;
        let batch_va = slot.bo.gpu_va() + IOH_REGION_BYTES as u64;
        self.fence
            .submit_async(&self.device, self.queue_id, batch_va, seq)?;
        self.last_seq = seq;
        slot.busy = Some((engine, seq));
        Ok(())
    }
}

impl Drop for EngineQueue {
    fn drop(&mut self) {
        if let Some(ring) = &self.ring {
            let _ = ring.close_and_park();
        } else {
            let _ = self.wait(self.last_seq);
        }
        let _ = self.device.destroy_exec_queue(self.queue_id);
    }
}

struct BatchSlot {
    bo: XeBuffer,
    busy: Option<(XeEngine, u64)>,
}

/// Pending host-visible write state inside an open CCS batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostWriteState {
    /// No host-memory writes pending flush/ordering.
    Clean,
    /// `launch_xe_copy_d2h_uc` (`st.uc`) wrote to Host SYSMEM; needs HDC/DC + `pipe_control_flush`.
    UncachedD2h,
    /// A CCS kernel wrote to Host SYSMEM through L3 WB; needs full `flush_llc`.
    CachedL3Sysmem,
}

impl HostWriteState {
    fn mark_uncached_d2h(&mut self) {
        if *self == Self::Clean {
            *self = Self::UncachedD2h;
        }
    }

    const fn needs_llc_flush(self) -> bool {
        matches!(self, Self::CachedL3Sysmem)
    }

    const fn needs_dc_flush(self) -> bool {
        matches!(self, Self::UncachedD2h)
    }
}

/// Tracks whether a BCS batch modified device VRAM (requiring CCS cache invalidation on next read).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BcsWriteTarget {
    /// Only Host SYSMEM was written (pure D2H); VRAM contents are unchanged.
    HostOnly,
    /// At least one BCS command wrote to device VRAM (`H2D`, `D2D`, or `fill_zero`).
    Vram,
}

struct OpenBatch {
    engine: XeEngine,
    slot: usize,
    ioh_base_va: u64,
    ioh_slot_offset: usize,
    stage_slot_offset: usize,
    ioh_uncached: bool,
    cmd: Vec<u32>,
    ioh: Vec<u8>,
    h2d_stage: Vec<u8>,
    ccs_state: Option<CcsMode>,
    host_write: HostWriteState,
    llc_flushed: bool,
    bcs_write_target: BcsWriteTarget,
    /// `true` immediately after a CCS `COMPUTE_WALKER` whose post-dispatch `PIPE_CONTROL`
    /// already flushed HDC/untyped data port and stalled CS, so a back-to-back `barrier()`
    /// avoids emitting a redundant second `PIPE_CONTROL` stall.
    post_walker_flushed: bool,
}

impl OpenBatch {
    fn push_ioh(&mut self, bytes: &[u8]) -> u32 {
        let off = self.ioh.len();
        self.ioh.extend_from_slice(bytes);
        self.ioh.resize(self.ioh.len().next_multiple_of(64), 0);
        (self.ioh_slot_offset + off) as u32
    }

    fn push_h2d_stage(&mut self, bytes: &[u8]) -> u64 {
        let off = self.h2d_stage.len();
        self.h2d_stage.extend_from_slice(bytes);
        self.h2d_stage
            .resize(self.h2d_stage.len().next_multiple_of(64), 0);
        self.ioh_base_va + (self.stage_slot_offset + off) as u64
    }

    fn finish_walker_signal(&mut self, sig: &XeSignal, folded_host_fence: bool) {
        if folded_host_fence {
            encode_ccs_vram_signal_store(sig, &mut self.cmd);
            self.host_write = HostWriteState::Clean;
            return;
        }
        let flush_mem = sig.timestamp_va.is_none() && self.host_write.needs_llc_flush();
        encode_signal_stores(
            XeEngine::Ccs,
            sig.vram_va,
            Some(sig.host_va),
            sig.value,
            flush_mem,
            &mut self.cmd,
        );
        if flush_mem {
            self.host_write = HostWriteState::Clean;
            self.llc_flushed = true;
        }
    }
}

/// In-order direct `xe.ko` command stream (one per `ImmediateList` / `CommandQueue`).
pub(crate) struct XeStreamQueue {
    device: XeDevice,
    // Engine queues drop (parking CCS ring / draining last batch) before slot BOs are released.
    ccs: Option<EngineQueue>,
    bcs: Option<EngineQueue>,
    home: XeEngine,
    use_ccs_ring: bool,
    coherence: Arc<XeCoherenceState>,
    seen_bcs_epoch: u64,
    seen_vm_bind_seq: u64,
    seen_ccs_park_count: u64,
    instruction_base_va: u64,
    private_scratch_va: u64,
    zero_chunk_va: u64,
    ccs_copy_kernel: CcsCopyKernelSlot,
    ccs_d2h_uc_kernel: CcsCopyKernelSlot,
    open: Option<OpenBatch>,
    cmd_scratch: Vec<u32>,
    ioh_scratch: Vec<u8>,
    h2d_stage_scratch: Vec<u8>,
    slots: Vec<BatchSlot>,
    next_slot: usize,
    handoff: XeBuffer,
    handoff_seq: u64,
    last_submitted: Option<XeEngine>,
    /// Last CCS hardware LRC state (`(ioh_base_va, CcsMode)`) programmed on `self.ccs`; reused
    /// across consecutive CCS batches sharing the same `GeneralStateBaseAddress`.
    ccs_lrc_state: Option<(u64, CcsMode)>,
}

impl XeStreamQueue {
    /// Create a stream whose barriers default to `home` (CCS for compute, BCS for copy lists).
    pub(crate) fn new(backend: &XeBackend, home: XeEngine) -> L0Result<Self> {
        let device = backend.device().clone();
        // Zero-cleared by xe.ko at creation, matching `handoff_seq == 0`.
        let handoff = XeBuffer::alloc_vram(&device, 64)?;
        let coherence = backend.coherence();
        let seen_bcs_epoch = coherence.bcs_write_epoch();
        let seen_vm_bind_seq = device.vm_bind_seq();
        Ok(Self {
            device,
            ccs: None,
            bcs: None,
            home,
            use_ccs_ring: persistent_ring_enabled(),
            coherence,
            seen_bcs_epoch,
            seen_vm_bind_seq,
            seen_ccs_park_count: 0,
            instruction_base_va: backend.instruction_base_va(),
            private_scratch_va: backend.private_scratch_va(),
            zero_chunk_va: backend.zero_chunk_va(),
            ccs_copy_kernel: backend.ccs_copy_kernel_slot(),
            ccs_d2h_uc_kernel: backend.ccs_d2h_uc_kernel_slot(),
            open: None,
            cmd_scratch: Vec::with_capacity(4096),
            ioh_scratch: Vec::with_capacity(48 * 1024),
            h2d_stage_scratch: Vec::with_capacity(RING_SLOT_STAGE_BYTES),
            slots: Vec::new(),
            next_slot: 0,
            handoff,
            handoff_seq: 0,
            last_submitted: None,
            ccs_lrc_state: None,
        })
    }

    fn gen(&self) -> XeGen {
        self.device.info().gen
    }

    fn engine_queue(&mut self, engine: XeEngine) -> L0Result<&mut EngineQueue> {
        let use_ring = self.use_ccs_ring && engine == XeEngine::Ccs;
        let slot = match engine {
            XeEngine::Ccs => &mut self.ccs,
            XeEngine::Bcs => &mut self.bcs,
        };
        if slot.is_none() {
            *slot = Some(EngineQueue::create(
                &self.device,
                engine,
                use_ring,
                &self.coherence,
            )?);
        }
        slot.as_mut()
            .ok_or_else(|| L0Error::InvalidArgument("engine queue missing".into()))
    }

    fn wait_engine_seq(&self, engine: XeEngine, seq: u64) -> L0Result<()> {
        let q = match engine {
            XeEngine::Ccs => self.ccs.as_ref(),
            XeEngine::Bcs => self.bcs.as_ref(),
        };
        q.map_or(Ok(()), |q| q.wait(seq))
    }

    fn slot_limits(&self, engine: XeEngine) -> (usize, usize, usize, usize) {
        if engine == XeEngine::Ccs && self.use_ccs_ring {
            (
                RING_SLOT_CMD_DWORDS,
                RING_SLOT_IOH_BYTES,
                RING_SLOT_STAGE_BYTES,
                RING_TAIL_DWORDS + TAIL_RESERVE_DWORDS,
            )
        } else {
            (CMD_REGION_DWORDS, IOH_REGION_BYTES, 0, TAIL_RESERVE_DWORDS)
        }
    }

    /// Ensure an open batch on `engine` with room for `need_dw` command DWords and `need_ioh` bytes.
    fn begin(
        &mut self,
        engine: XeEngine,
        need_dw: usize,
        need_ioh: usize,
    ) -> L0Result<&mut OpenBatch> {
        self.begin_inner(engine, need_dw, need_ioh, 0, false)
    }

    fn begin_bcs(&mut self, need_dw: usize, skip_ccs_park: bool) -> L0Result<&mut OpenBatch> {
        self.begin_inner(XeEngine::Bcs, need_dw, 0, 0, skip_ccs_park)
    }

    fn begin_with_stage(
        &mut self,
        engine: XeEngine,
        need_dw: usize,
        need_ioh: usize,
        need_stage: usize,
    ) -> L0Result<&mut OpenBatch> {
        self.begin_inner(engine, need_dw, need_ioh, need_stage, false)
    }

    fn begin_inner(
        &mut self,
        engine: XeEngine,
        need_dw: usize,
        need_ioh: usize,
        need_stage: usize,
        skip_bcs_ccs_park: bool,
    ) -> L0Result<&mut OpenBatch> {
        let (max_cmd_dw, max_ioh_bytes, max_stage_bytes, tail_reserve) = self.slot_limits(engine);
        if need_ioh + IOH_RESERVED > max_ioh_bytes {
            return Err(L0Error::InvalidArgument(format!(
                "indirect payload {need_ioh} B exceeds batch IOH capacity ({max_ioh_bytes} B)"
            )));
        }
        if need_stage > max_stage_bytes {
            return Err(L0Error::InvalidArgument(format!(
                "staged H2D {need_stage} B exceeds slot stage capacity ({max_stage_bytes} B)"
            )));
        }
        let must_rotate = self.open.as_ref().is_some_and(|b| {
            b.engine != engine
                || b.cmd.len() + need_dw + tail_reserve > max_cmd_dw
                || b.ioh.len() + need_ioh > max_ioh_bytes
                || b.h2d_stage.len() + need_stage > max_stage_bytes
        });
        let rotating_same_bcs = must_rotate
            && engine == XeEngine::Bcs
            && self
                .open
                .as_ref()
                .is_some_and(|b| b.engine == XeEngine::Bcs);
        if must_rotate {
            self.submit()?;
        }
        if self.open.is_none() {
            self.open_batch(engine, skip_bcs_ccs_park || rotating_same_bcs)?;
        }
        self.open
            .as_mut()
            .ok_or_else(|| L0Error::InvalidArgument("no open batch".into()))
    }

    fn is_slot_idle(&self, slot: &BatchSlot) -> bool {
        match slot.busy {
            None => true,
            Some((XeEngine::Ccs, seq)) => self.ccs.as_ref().is_none_or(|q| q.is_completed(seq)),
            Some((XeEngine::Bcs, seq)) => self.bcs.as_ref().is_none_or(|q| q.is_completed(seq)),
        }
    }

    fn open_batch(&mut self, engine: XeEngine, skip_bcs_ccs_park: bool) -> L0Result<()> {
        if engine == XeEngine::Bcs {
            // Bounded park on same-stream engine switch. Cross-stream CCS L3 flush is skipped
            // when the BCS batch explicitly waits on a CCS VRAM semaphore that already emitted
            // `encode_ccs_full_flush`, keeping the CCS persistent ring armed with zero host stall.
            if let Some(ccs) = self.ccs.as_ref() {
                ccs.park()?;
            }
            if !skip_bcs_ccs_park {
                self.coherence.prepare_bcs_read()?;
            }
        }
        self.engine_queue(engine)?;
        let (idx, ioh_base_va, ioh_slot_offset, stage_slot_offset, ioh_uncached) =
            if engine == XeEngine::Ccs && self.use_ccs_ring {
                let vm_seq = self.device.vm_bind_seq();
                let ccs = self
                    .ccs
                    .as_ref()
                    .ok_or_else(|| L0Error::InvalidArgument("CCS engine queue missing".into()))?;
                if vm_seq != self.seen_vm_bind_seq {
                    ccs.park()?;
                    self.seen_vm_bind_seq = vm_seq;
                }
                let parks = ccs.park_count();
                if parks != self.seen_ccs_park_count {
                    self.ccs_lrc_state = None;
                    self.seen_ccs_park_count = parks;
                }
                let (slot, ioh_base) = ccs.begin_ring_slot()?;
                (
                    slot,
                    ioh_base,
                    ring_slot_ioh_offset(slot),
                    ring_slot_stage_offset(slot),
                    false,
                )
            } else {
                // Prefer reusing the most recently used slot when already retired so consecutive
                // legacy CCS batches keep the same `GeneralStateBaseAddress` (`ioh_base_va`).
                let prev_idx = if self.slots.is_empty() {
                    None
                } else {
                    let p = (self.next_slot + self.slots.len() - 1) % self.slots.len();
                    self.is_slot_idle(&self.slots[p]).then_some(p)
                };
                let i = if let Some(p) = prev_idx {
                    self.slots[p].busy = None;
                    p
                } else {
                    let next = self.next_slot;
                    self.next_slot = (next + 1) % MAX_SLOTS;
                    if next == self.slots.len() {
                        self.slots.push(BatchSlot {
                            bo: XeBuffer::alloc_vram_mappable(&self.device, SLOT_BYTES)?,
                            busy: None,
                        });
                    } else if let Some((busy_engine, seq)) = self.slots[next].busy.take() {
                        self.wait_engine_seq(busy_engine, seq)?;
                    }
                    next
                };
                (i, self.slots[i].bo.gpu_va(), 0, 0, false)
            };

        let mut cmd = std::mem::take(&mut self.cmd_scratch);
        cmd.clear();
        let bcs_epoch = self.coherence.bcs_write_epoch();
        if self.last_submitted.is_some_and(|e| e != engine) {
            let wait = XeWait {
                vram_va: self.handoff.gpu_va(),
                value: self.handoff_seq,
                ccs_flushed_l3: false,
            };
            encode_wait(self.gen(), engine, &wait, &mut cmd);
        }
        if engine == XeEngine::Ccs && self.use_ccs_ring && bcs_epoch != self.seen_bcs_epoch {
            // A BCS DMA wrote VRAM since our last CCS batch; invalidate L3/DC/RO so CCS sees
            // fresh GDDR6 bytes (covers both cross-stream and same-stream BCS writes).
            self.seen_bcs_epoch = bcs_epoch;
            encode_ccs_sysmem_read_invalidate(&mut cmd);
        }
        let mut ioh = std::mem::take(&mut self.ioh_scratch);
        ioh.clear();
        ioh.resize(IOH_RESERVED, 0);
        let mut h2d_stage = std::mem::take(&mut self.h2d_stage_scratch);
        h2d_stage.clear();
        let inherited_ccs = (engine == XeEngine::Ccs && self.last_submitted != Some(XeEngine::Bcs))
            .then_some(self.ccs_lrc_state)
            .flatten()
            .filter(|&(va, _)| va == ioh_base_va)
            .map(|(_, s)| s);
        self.open = Some(OpenBatch {
            engine,
            slot: idx,
            ioh_base_va,
            ioh_slot_offset,
            stage_slot_offset,
            ioh_uncached,
            cmd,
            ioh,
            h2d_stage,
            ccs_state: inherited_ccs,
            host_write: HostWriteState::Clean,
            llc_flushed: false,
            bcs_write_target: BcsWriteTarget::HostOnly,
            post_walker_flushed: false,
        });
        Ok(())
    }

    /// Submit the open batch (if any) without waiting.
    pub(crate) fn flush(&mut self) -> L0Result<()> {
        self.submit()
    }

    fn submit(&mut self) -> L0Result<()> {
        let Some(mut batch) = self.open.take() else {
            return Ok(());
        };
        // On CCS, only flush the 16 MiB L3 to GDDR6/PCIe when a kernel wrote to SYSMEM since the
        // last flush (or when BCS ran); intra-VRAM CCS batches stay L3-hot across submissions.
        let need_flush = match batch.engine {
            XeEngine::Bcs => !batch.llc_flushed,
            XeEngine::Ccs => batch.host_write.needs_llc_flush() && !batch.llc_flushed,
        };
        let ccs_on_ring = batch.engine == XeEngine::Ccs && self.use_ccs_ring;
        if ccs_on_ring {
            if need_flush {
                encode_ccs_full_flush(&mut batch.cmd);
            }
        } else {
            self.handoff_seq += 1;
            encode_signal_stores(
                batch.engine,
                self.handoff.gpu_va(),
                None,
                self.handoff_seq,
                need_flush,
                &mut batch.cmd,
            );
        }
        let res = if ccs_on_ring {
            let q = self
                .ccs
                .as_mut()
                .ok_or_else(|| L0Error::InvalidArgument("CCS engine queue missing".into()))?;
            q.submit_ring_slot(
                batch.slot,
                &batch.ioh,
                &batch.h2d_stage,
                &mut batch.cmd,
                batch.host_write.needs_dc_flush(),
                &self.coherence,
            )
        } else {
            let slot = &mut self.slots[batch.slot];
            let q = match batch.engine {
                XeEngine::Ccs => self.ccs.as_mut(),
                XeEngine::Bcs => self.bcs.as_mut(),
            }
            .ok_or_else(|| L0Error::InvalidArgument("engine queue missing".into()))?;
            q.submit_slot(slot, batch.engine, &batch.ioh, &mut batch.cmd)
        };
        self.cmd_scratch = batch.cmd;
        self.ioh_scratch = batch.ioh;
        self.h2d_stage_scratch = batch.h2d_stage;
        res?;
        if ccs_on_ring && !batch.llc_flushed && !need_flush {
            self.coherence.mark_ccs_l3_dirty();
        }
        if batch.engine == XeEngine::Bcs && batch.bcs_write_target == BcsWriteTarget::Vram {
            self.coherence.note_bcs_write();
        }
        if batch.engine == XeEngine::Ccs {
            self.ccs_lrc_state = batch.ccs_state.map(|s| (batch.ioh_base_va, s));
        }
        self.last_submitted = Some(batch.engine);
        Ok(())
    }

    /// Submit the open batch and block until every submitted batch has retired.
    ///
    /// Keeps the CCS persistent ring armed across decode-step syncs (zero ioctls on hot path).
    pub(crate) fn synchronize(&mut self) -> L0Result<()> {
        self.submit()?;
        for q in [self.ccs.as_ref(), self.bcs.as_ref()].into_iter().flatten() {
            q.wait_idle()?;
        }
        self.slots.iter_mut().for_each(|s| s.busy = None);
        Ok(())
    }

    /// Submit any open batch, drain BCS, and cleanly park the CCS persistent ring.
    pub(crate) fn park(&mut self) -> L0Result<()> {
        self.submit()?;
        if let Some(bcs) = self.bcs.as_ref() {
            bcs.wait_idle()?;
        }
        if let Some(ccs) = self.ccs.as_ref() {
            ccs.wait_idle()?;
            ccs.park()?;
        }
        self.slots.iter_mut().for_each(|s| s.busy = None);
        Ok(())
    }

    /// Append a kernel launch on CCS.
    pub(crate) fn launch(
        &mut self,
        kernel: &LoadedKernel,
        group_size: [u32; 3],
        group_count: [u32; 3],
        args: &[XeKernelArg<'_>],
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let reads_host_svm = self.use_ccs_ring
            && args
                .iter()
                .any(|a| matches!(a, XeKernelArg::DevicePtr(va) if *va >= XE_BUMP_VA_LIMIT));
        self.launch_inner(
            kernel,
            group_size,
            group_count,
            args,
            signal,
            wait,
            reads_host_svm,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CCS kernel launch with optional Host SYSMEM L3 read invalidation"
    )]
    fn launch_inner(
        &mut self,
        kernel: &LoadedKernel,
        group_size: [u32; 3],
        group_count: [u32; 3],
        args: &[XeKernelArg<'_>],
        signal: Option<&XeSignal>,
        wait: &[XeWait],
        invalidate_sysmem_read: bool,
    ) -> L0Result<()> {
        let gen = self.gen();
        let payload = pack_kernel_payload(
            gen,
            kernel,
            group_size,
            group_count,
            args,
            self.private_scratch_va,
        )?;
        let instruction_base_va = self.instruction_base_va;
        let need = LAUNCH_DWORDS + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 6;
        let cache_policy =
            if self.ccs_lrc_state.is_none() || self.last_submitted == Some(XeEngine::Bcs) {
                CcsCachePolicy::InvalidateAll
            } else {
                CcsCachePolicy::ReuseInstructionHeap
            };
        let b = self.begin(XeEngine::Ccs, need, payload.ioh_bytes.len())?;
        for w in wait {
            encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
        }
        if invalidate_sysmem_read {
            encode_ccs_sysmem_read_invalidate(&mut b.cmd);
        }
        let ioh_offset = b.push_ioh(&payload.ioh_bytes);
        let env = &kernel.ze_info.execution_env;
        let state = CcsMode {
            has_dpas: env.has_dpas,
            large_grf: env.grf_count > 128,
            disable_eu_fusion: env.require_disable_eufusion
                || is_fused_eu_disabled_for_dpas(gen, env.has_dpas, group_size, group_count),
        };
        match b.ccs_state {
            None => encode_ccs_batch_preamble(
                gen,
                instruction_base_va,
                b.ioh_base_va,
                state,
                cache_policy,
                b.ioh_uncached,
                &mut b.cmd,
            ),
            Some(prev) => encode_ccs_mode_switch(
                gen,
                Some(prev.tuple()),
                state.has_dpas,
                state.large_grf,
                state.disable_eu_fusion,
                &mut b.cmd,
            ),
        }
        b.ccs_state = Some(state);
        b.llc_flushed = false;
        if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
            encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
        }
        let (post_sync, fold_host_fence) = match signal {
            Some(sig) if sig.timestamp_va.is_none() && !b.host_write.needs_llc_flush() => (
                WalkerPostSync::HostFence {
                    host_va: sig.host_va,
                    value: sig.value,
                },
                true,
            ),
            Some(sig) if sig.timestamp_va.is_some() => (
                WalkerPostSync::Timestamp(sig.timestamp_va.unwrap_or(0) + TS_END_DELTA),
                false,
            ),
            _ => (WalkerPostSync::None, false),
        };
        encode_compute_walker_with_post_sync(
            gen,
            kernel,
            &payload,
            ioh_offset,
            group_size,
            group_count,
            post_sync,
            false,
            &mut b.cmd,
        );
        if let Some(sig) = signal {
            b.finish_walker_signal(sig, fold_host_fence);
        }
        b.post_walker_flushed = true;
        Ok(())
    }

    /// Append an H2D copy, keeping tiny uploads (`<= 256 B`) inline via `MI_STORE_DATA_IMM`
    /// and medium uploads (`257..=4096 B`) staged into the ring slot's `PAT = UC` WC VRAM slice
    /// for a zero-L3-flush VRAM->VRAM `CaptureAuxSlice` copy.
    pub(crate) fn copy_h2d(
        &mut self,
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        src_bytes: &[u8],
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let len = src_bytes.len();
        let on_ccs = self.home == XeEngine::Ccs
            && self.open.as_ref().is_none_or(|b| b.engine == XeEngine::Ccs);
        let inline_ccs = on_ccs
            && len > 0
            && len <= INLINE_CCS_H2D_MAX_BYTES
            && dst.0.is_multiple_of(4)
            && len.is_multiple_of(4);
        if inline_ccs {
            let gen = self.gen();
            let need = (len / 8 + 2) * 5 + 6 + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
            let b = self.begin(XeEngine::Ccs, need, 0)?;
            for w in wait {
                encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
            }
            if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
                encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
            }
            encode_inline_write_ccs(dst.0, src_bytes, &mut b.cmd)?;
            b.llc_flushed = false;
            b.post_walker_flushed = false;
            if let Some(sig) = signal {
                encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
                b.llc_flushed = sig.timestamp_va.is_none();
            }
            return Ok(());
        }
        let staged_vram_h2d = on_ccs
            && self.use_ccs_ring
            && len > INLINE_CCS_H2D_MAX_BYTES
            && len <= STAGED_CCS_H2D_CHUNKED_MAX_BYTES
            && dst.0.is_multiple_of(64)
            && len.is_multiple_of(4)
            && self.ccs_copy_kernel().is_some();
        if staged_vram_h2d {
            let mut off = 0usize;
            while off < len {
                let piece = (len - off).min(RING_SLOT_STAGE_BYTES);
                let (is_first, is_last) = (off == 0, off + piece == len);
                let need_dw = LAUNCH_DWORDS
                    + 360
                    + if is_first {
                        wait.len() * WAIT_DWORDS
                    } else {
                        0
                    }
                    + if is_last { SIGNAL_DWORDS } else { 0 };
                // Reserve CMD + IOH + stage up front so `self.copy` never rotates slots after `stage_va`.
                let stage_va = {
                    let b = self.begin_with_stage(
                        XeEngine::Ccs,
                        need_dw,
                        STAGED_CCS_H2D_IOH_RESERVE,
                        piece.next_multiple_of(64),
                    )?;
                    b.push_h2d_stage(&src_bytes[off..off + piece])
                };
                self.copy(
                    (dst.0 + off as u64, dst.1),
                    (stage_va, XeBufferPlacement::Vram),
                    piece,
                    if is_last { signal } else { None },
                    if is_first { wait } else { &[] },
                )?;
                off += piece;
            }
            return Ok(());
        }
        self.copy(dst, src, len, signal, wait)
    }

    fn ccs_copy_kernel(&self) -> Option<(Arc<XeModuleImage>, Arc<LoadedKernel>)> {
        let guard = self.ccs_copy_kernel.lock().ok()?;
        let (weak_img, kernel) = guard.as_ref()?;
        Some((weak_img.upgrade()?, Arc::clone(kernel)))
    }

    fn ccs_d2h_uc_kernel(&self) -> Option<(Arc<XeModuleImage>, Arc<LoadedKernel>)> {
        let guard = self.ccs_d2h_uc_kernel.lock().ok()?;
        let (weak_img, kernel) = guard.as_ref()?;
        Some((weak_img.upgrade()?, Arc::clone(kernel)))
    }

    /// Launch the 256B-streaming ESIMD copy kernel (`CaptureAuxSlice`, `num_aux=1, aux_slot=0`)
    /// directly on CCS for `total_chunks * 256` bytes (`src_va` and `dst_va` 64B-aligned).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal CCS copy kernel dispatch"
    )]
    fn launch_ccs_copy_chunks(
        &mut self,
        kernel: &LoadedKernel,
        src_va: u64,
        src_is_system: bool,
        dst_va: u64,
        dst_is_system: bool,
        total_chunks: usize,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let full_rows = total_chunks / CCS_COPY_ROW_CHUNKS;
        let rem_chunks = total_chunks % CCS_COPY_ROW_CHUNKS;
        let one_i32 = 1i32.to_le_bytes();
        let zero_i32 = 0i32.to_le_bytes();
        let mut cur_wait = wait;
        let mut need_sysmem_inv = self.use_ccs_ring && src_is_system;
        if full_rows > 0 {
            let chunks_b = (CCS_COPY_ROW_CHUNKS as i32).to_le_bytes();
            let hidden_b = ((CCS_COPY_ROW_CHUNKS * 128) as i32).to_le_bytes();
            let sig = (rem_chunks == 0).then_some(signal).flatten();
            let args = [
                XeKernelArg::ByValue(&chunks_b),
                XeKernelArg::ByValue(&hidden_b),
                XeKernelArg::ByValue(&one_i32),
                XeKernelArg::ByValue(&zero_i32),
                XeKernelArg::DevicePtr(src_va),
                XeKernelArg::DevicePtr(dst_va),
            ];
            self.launch_inner(
                kernel,
                [8, 1, 1],
                [(CCS_COPY_ROW_CHUNKS / 8) as u32, full_rows as u32, 1],
                &args,
                if dst_is_system { None } else { sig },
                cur_wait,
                need_sysmem_inv,
            )?;
            need_sysmem_inv = false;
            if dst_is_system {
                if let Some(b) = self.open.as_mut() {
                    b.host_write = HostWriteState::CachedL3Sysmem;
                }
                if let Some(s) = sig {
                    self.emit_ccs_signal(s)?;
                }
            }
            cur_wait = &[];
        }
        if rem_chunks > 0 {
            let off = (full_rows * CCS_COPY_ROW_CHUNKS * CCS_COPY_CHUNK_BYTES) as u64;
            let chunks_b = (rem_chunks as i32).to_le_bytes();
            let hidden_b = ((rem_chunks * 128) as i32).to_le_bytes();
            let args = [
                XeKernelArg::ByValue(&chunks_b),
                XeKernelArg::ByValue(&hidden_b),
                XeKernelArg::ByValue(&one_i32),
                XeKernelArg::ByValue(&zero_i32),
                XeKernelArg::DevicePtr(src_va + off),
                XeKernelArg::DevicePtr(dst_va + off),
            ];
            self.launch_inner(
                kernel,
                [8, 1, 1],
                [rem_chunks.div_ceil(8) as u32, 1, 1],
                &args,
                if dst_is_system { None } else { signal },
                cur_wait,
                need_sysmem_inv,
            )?;
            if dst_is_system {
                if let Some(b) = self.open.as_mut() {
                    b.host_write = HostWriteState::CachedL3Sysmem;
                }
                if let Some(s) = signal {
                    self.emit_ccs_signal(s)?;
                }
            }
        }
        Ok(())
    }

    fn emit_ccs_signal(&mut self, sig: &XeSignal) -> L0Result<()> {
        let b = self.begin(XeEngine::Ccs, SIGNAL_DWORDS + 8, 0)?;
        if let Some(ts) = sig.timestamp_va {
            encode_timestamp(XeEngine::Ccs, ts + TS_END_DELTA, &mut b.cmd);
        }
        let flush_mem = sig.timestamp_va.is_none() && b.host_write.needs_llc_flush();
        encode_signal_stores(
            XeEngine::Ccs,
            sig.vram_va,
            Some(sig.host_va),
            sig.value,
            flush_mem,
            &mut b.cmd,
        );
        if flush_mem {
            b.host_write = HostWriteState::Clean;
            b.llc_flushed = true;
        }
        Ok(())
    }

    /// Append a linear copy on CCS (`launch_xe_copy_d2h_uc` for 4B-aligned `<= 16 KiB` D2H with
    /// L1/L2 uncached PCIe stores, `MI_COPY_MEM_MEM` for `<= 256 B` D2D/fallback, and the
    /// 256B-streaming ESIMD copy kernel for larger aligned transfers on compute streams) or BCS.
    pub(crate) fn copy(
        &mut self,
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        len: usize,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let gen = self.gen();
        let on_ccs = self.home == XeEngine::Ccs
            && self.open.as_ref().is_none_or(|b| b.engine == XeEngine::Ccs);
        if let Some((group_size, group_count, n_dwords)) =
            plan_ccs_d2h_uc_copy(on_ccs, src, dst, len)
        {
            if let Some((_img, kernel)) = self.ccs_d2h_uc_kernel() {
                // `launch_xe_copy_d2h_uc` writes with L1/L2 uncached directly to coherent PCIe
                // Host SYSMEM (never reading Host SYSMEM), so `host_write` stays off L3 WB and
                // no Host SYSMEM read invalidation or 16 MiB L3 flush is needed.
                let n_dwords_b = n_dwords.to_le_bytes();
                let args = [
                    XeKernelArg::DevicePtr(src.0),
                    XeKernelArg::DevicePtr(dst.0),
                    XeKernelArg::ByValue(&n_dwords_b),
                ];
                let res =
                    self.launch_inner(&kernel, group_size, group_count, &args, signal, wait, false);
                // If no host-ordered fence signal was folded into this launch, ask the ring tail
                // to flush HDC/DC before writing the completion mailbox so `st.uc` PCIe stores
                // reach Host RAM before `synchronize()` returns.
                if res.is_ok() && signal.is_none_or(|s| s.timestamp_va.is_some()) {
                    if let Some(b) = self.open.as_mut() {
                        b.host_write.mark_uncached_d2h();
                    }
                }
                return res;
            }
        }
        if on_ccs
            && len > 0
            && len <= INLINE_CCS_COPY_MAX_BYTES
            && src.0.is_multiple_of(4)
            && dst.0.is_multiple_of(4)
            && len.is_multiple_of(4)
        {
            return self.copy_mem_mem_ccs(dst, src, len, signal, wait);
        }
        let body = len & !(CCS_COPY_CHUNK_BYTES - 1);
        let tail = len - body;
        if on_ccs
            && body > 0
            && src.0.is_multiple_of(64)
            && dst.0.is_multiple_of(64)
            && (tail == 0 || tail.is_multiple_of(4))
        {
            if let Some((_img, kernel)) = self.ccs_copy_kernel() {
                let body_sig = (tail == 0).then_some(signal).flatten();
                self.launch_ccs_copy_chunks(
                    &kernel,
                    src.0,
                    src.1 == XeBufferPlacement::System,
                    dst.0,
                    dst.1 == XeBufferPlacement::System,
                    body / CCS_COPY_CHUNK_BYTES,
                    body_sig,
                    wait,
                )?;
                if tail > 0 {
                    let off = body as u64;
                    self.copy_mem_mem_ccs(
                        (dst.0 + off, dst.1),
                        (src.0 + off, src.1),
                        tail,
                        signal,
                        &[],
                    )?;
                }
                return Ok(());
            }
        }
        let blits = len / (64 * 1024 * 1024) + 4;
        let need = blits * BLIT_DWORDS + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 16;
        let b = self.begin_bcs(need, bcs_wait_skips_ccs_park(wait))?;
        if bcs_copy_writes_vram(dst.1) {
            b.bcs_write_target = BcsWriteTarget::Vram;
        }
        bcs_op(gen, b, signal, wait, |out| {
            encode_bcs_blits(gen, src.0, src.1, dst.0, dst.1, len, out)
        })
    }

    fn copy_mem_mem_ccs(
        &mut self,
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        len: usize,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let gen = self.gen();
        let inv_sysmem = self.use_ccs_ring && src.1 == XeBufferPlacement::System;
        let need = (len / 4) * 5 + 18 + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
        let b = self.begin(XeEngine::Ccs, need, 0)?;
        for w in wait {
            encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
        }
        if inv_sysmem {
            encode_ccs_sysmem_read_invalidate(&mut b.cmd);
        }
        if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
            encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
        }
        encode_mem_copy_ccs(
            src.0,
            dst.0,
            len,
            dst.1 == XeBufferPlacement::Vram,
            &mut b.cmd,
        )?;
        b.llc_flushed = false;
        b.post_walker_flushed = false;
        if let Some(sig) = signal {
            let flush_mem = sig.timestamp_va.is_none() && b.host_write.needs_llc_flush();
            if let Some(ts) = sig.timestamp_va {
                encode_timestamp(XeEngine::Ccs, ts + TS_END_DELTA, &mut b.cmd);
            }
            encode_signal_stores(
                XeEngine::Ccs,
                sig.vram_va,
                Some(sig.host_va),
                sig.value,
                flush_mem,
                &mut b.cmd,
            );
            if flush_mem {
                b.host_write = HostWriteState::Clean;
                b.llc_flushed = true;
            }
        }
        Ok(())
    }

    /// Append a zero fill of `[dst_va, dst_va + len)`.
    ///
    /// Small 4-byte-aligned fills (`<= 4 KiB`) on a CCS stream stay inline via `MI_STORE_DATA_IMM`;
    /// larger 64B-aligned fills on CCS replicate the zero chunk via the ESIMD copy kernel; all
    /// remaining fills use chunked BCS block copies.
    pub(crate) fn fill_zero(
        &mut self,
        dst_va: u64,
        len: usize,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let on_ccs = self.home == XeEngine::Ccs
            && self.open.as_ref().is_none_or(|b| b.engine == XeEngine::Ccs);
        let inline_ccs = on_ccs
            && len > 0
            && len <= INLINE_CCS_FILL_MAX_BYTES
            && dst_va.is_multiple_of(4)
            && len.is_multiple_of(4);
        let gen = self.gen();
        if inline_ccs {
            let need = (len / 8 + 2) * 5 + 6 + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
            let b = self.begin(XeEngine::Ccs, need, 0)?;
            for w in wait {
                encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
            }
            if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
                encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
            }
            encode_zero_fill_ccs(dst_va, len, &mut b.cmd)?;
            b.llc_flushed = false;
            b.post_walker_flushed = false;
            if let Some(sig) = signal {
                encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
                b.llc_flushed = sig.timestamp_va.is_none();
            }
            return Ok(());
        }
        if on_ccs
            && len >= CCS_COPY_CHUNK_BYTES
            && dst_va.is_multiple_of(64)
            && len.is_multiple_of(4)
        {
            if let Some((_img, kernel)) = self.ccs_copy_kernel() {
                let zero_va = self.zero_chunk_va;
                let body_total = len & !(CCS_COPY_CHUNK_BYTES - 1);
                let tail = len - body_total;
                let mut done = 0usize;
                let mut cur_wait = wait;
                while done < body_total {
                    let piece = (body_total - done).min(ZERO_CHUNK_BYTES);
                    let is_last = done + piece == body_total && tail == 0;
                    self.launch_ccs_copy_chunks(
                        &kernel,
                        zero_va,
                        false,
                        dst_va + done as u64,
                        false,
                        piece / CCS_COPY_CHUNK_BYTES,
                        is_last.then_some(signal).flatten(),
                        cur_wait,
                    )?;
                    cur_wait = &[];
                    done += piece;
                }
                if tail > 0 {
                    let need = (tail / 8 + 2) * 5 + 6 + SIGNAL_DWORDS + 8;
                    let b = self.begin(XeEngine::Ccs, need, 0)?;
                    encode_zero_fill_ccs(dst_va + body_total as u64, tail, &mut b.cmd)?;
                    if let Some(sig) = signal {
                        encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
                    }
                }
                return Ok(());
            }
        }
        let zero_va = self.zero_chunk_va;
        let mut done = 0usize;
        while done < len {
            let piece = (len - done).min(FILL_BYTES_PER_BATCH);
            let last = done + piece == len;
            let chunks = piece.div_ceil(ZERO_CHUNK_BYTES);
            let need = chunks * BLITS_PER_CHUNK * BLIT_DWORDS + wait.len() * WAIT_DWORDS + 64;
            let waits = if done == 0 { wait } else { &[] };
            let b = self.begin_bcs(need, bcs_wait_skips_ccs_park(waits))?;
            b.bcs_write_target = BcsWriteTarget::Vram;
            let sig = if last { signal } else { None };
            bcs_op(gen, b, sig, waits, |out| {
                (0..piece).step_by(ZERO_CHUNK_BYTES).try_for_each(|off| {
                    let n = (piece - off).min(ZERO_CHUNK_BYTES);
                    encode_bcs_blits(
                        gen,
                        zero_va,
                        XeBufferPlacement::Vram,
                        dst_va + (done + off) as u64,
                        XeBufferPlacement::Vram,
                        n,
                        out,
                    )
                })
            })?;
            done += piece;
        }
        Ok(())
    }

    /// Flush CCS L3/LLC caches to GDDR6 VRAM and emit a VRAM-local semaphore signal for a
    /// waiting hardware BCS queue (`PIPE_CONTROL(flush_llc)` + `MI_STORE_DATA_IMM`), keeping
    /// the CCS persistent ring armed with zero host stall.
    pub(crate) fn signal_vram_for_bcs(&mut self, sig: &XeSignal) -> L0Result<()> {
        let b = self.begin(XeEngine::Ccs, SIGNAL_DWORDS + 16, 0)?;
        encode_signal_stores(
            XeEngine::Ccs,
            sig.vram_va,
            Some(sig.host_va),
            sig.value,
            true,
            &mut b.cmd,
        );
        b.host_write = HostWriteState::Clean;
        b.llc_flushed = true;
        b.post_walker_flushed = true;
        Ok(())
    }

    /// Append an execution/memory barrier on the open engine (or the stream's home engine).
    pub(crate) fn barrier(&mut self, signal: Option<&XeSignal>, wait: &[XeWait]) -> L0Result<()> {
        let engine = self.open.as_ref().map_or(self.home, |b| b.engine);
        let gen = self.gen();
        let need = wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
        let b = if engine == XeEngine::Bcs {
            self.begin_bcs(need, bcs_wait_skips_ccs_park(wait))?
        } else {
            self.begin(engine, need, 0)?
        };
        for w in wait {
            encode_wait(gen, engine, w, &mut b.cmd);
            b.post_walker_flushed = false;
        }
        let already_flushed = engine == XeEngine::Ccs && b.post_walker_flushed;
        match engine {
            XeEngine::Ccs if already_flushed => {}
            XeEngine::Ccs => {
                PipeControl {
                    hdc_pipeline_flush_enable: true,
                    untyped_data_port_cache_flush_enable: true,
                    command_streamer_stall_enable: true,
                    ..Default::default()
                }
                .emit(&mut b.cmd);
                b.post_walker_flushed = true;
            }
            XeEngine::Bcs => MiFlushDw::default().emit(&mut b.cmd),
        }
        if let Some(sig) = signal {
            match engine {
                XeEngine::Ccs => {
                    if let Some(ts) = sig.timestamp_va {
                        encode_timestamp(XeEngine::Ccs, ts + TS_END_DELTA, &mut b.cmd);
                    }
                    let flush_mem = sig.timestamp_va.is_none() && b.host_write.needs_llc_flush();
                    if already_flushed && !flush_mem && sig.timestamp_va.is_none() {
                        encode_ccs_signal_stores_posted(sig, &mut b.cmd);
                    } else {
                        encode_signal_stores(
                            XeEngine::Ccs,
                            sig.vram_va,
                            Some(sig.host_va),
                            sig.value,
                            flush_mem,
                            &mut b.cmd,
                        );
                    }
                    if flush_mem {
                        b.host_write = HostWriteState::Clean;
                        b.llc_flushed = true;
                    }
                }
                XeEngine::Bcs => encode_signal(XeEngine::Bcs, sig, &mut b.cmd),
            }
        }
        Ok(())
    }

    /// Append a second-level CCS batch (a closed `CommandListGraph`) via `MI_BATCH_BUFFER_START`.
    pub(crate) fn execute_second_level(
        &mut self,
        batch_va: u64,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let gen = self.gen();
        let invalidate_for_ring = self.use_ccs_ring;
        let need = wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 16;
        let b = self.begin(XeEngine::Ccs, need, 0)?;
        for w in wait {
            encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
        }
        if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
            encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
        }
        if invalidate_for_ring {
            // Ensure mutable-graph WC patches in second-level BOs are observed by L3/CS/CFE
            // without a KMD exec prologue.
            PipeControl {
                hdc_pipeline_flush_enable: true,
                untyped_data_port_cache_flush_enable: true,
                dc_flush_enable: true,
                flush_llc: true,
                command_streamer_stall_enable: true,
                command_cache_invalidate_enable: true,
                state_cache_invalidation_enable: true,
                constant_cache_invalidation_enable: true,
                texture_cache_invalidation_enable: true,
                vf_cache_invalidation_enable: true,
                l3_read_only_cache_invalidation_enable: true,
                pipe_control_flush_enable: true,
                ..Default::default()
            }
            .emit(&mut b.cmd);
        }
        MiBatchBufferStart {
            address_space_indicator: MiBatchBufferStart::ASI_PPGTT,
            second_level_batch_buffer:
                MiBatchBufferStart::SECOND_LEVEL_BATCH_BUFFER_SECOND_LEVEL_BATCH,
            batch_buffer_start_address: batch_va,
            ..Default::default()
        }
        .emit(&mut b.cmd);
        // The graph programs its own STATE_BASE_ADDRESS (its own IOH base); re-emit ours next.
        b.ccs_state = None;
        b.llc_flushed = false;
        b.post_walker_flushed = false;
        if let Some(sig) = signal {
            encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
            b.llc_flushed = sig.timestamp_va.is_none();
        }
        Ok(())
    }
}

impl Drop for XeStreamQueue {
    fn drop(&mut self) {
        let _ = self.park();
    }
}

fn bcs_op(
    gen: XeGen,
    b: &mut OpenBatch,
    signal: Option<&XeSignal>,
    wait: &[XeWait],
    encode: impl FnOnce(&mut Vec<u32>) -> L0Result<()>,
) -> L0Result<()> {
    for w in wait {
        encode_wait(gen, XeEngine::Bcs, w, &mut b.cmd);
    }
    if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
        encode_timestamp(XeEngine::Bcs, ts, &mut b.cmd);
    }
    encode(&mut b.cmd)?;
    MiFlushDw {
        flush_llc: true,
        ..Default::default()
    }
    .emit(&mut b.cmd);
    if let Some(sig) = signal {
        encode_signal(XeEngine::Bcs, sig, &mut b.cmd);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_ccs_d2h_uc_routes_4b_to_16kib_aligned_vram_to_system_copies() {
        let vram = (0x10_0000_0000, XeBufferPlacement::Vram);
        let sys = (0x10_0020_0000, XeBufferPlacement::System);
        let sys_unaligned16 = (0x10_0020_0004, XeBufferPlacement::System);

        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, sys, 4),
            Some(([8, 1, 1], [1, 1, 1], 1))
        );
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, sys, 40),
            Some(([8, 1, 1], [1, 1, 1], 10))
        );
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, sys_unaligned16, 132),
            Some(([8, 1, 1], [1, 1, 1], 33))
        );
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, sys, 4096),
            Some(([8, 1, 1], [2, 1, 1], 1024))
        );
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, sys, 16384),
            Some(([8, 1, 1], [8, 1, 1], 4096))
        );
    }

    #[test]
    fn plan_ccs_d2h_uc_rejects_oversized_unaligned_and_non_d2h_transfers() {
        let vram = (0x10_0000_0000, XeBufferPlacement::Vram);
        let sys = (0x10_0020_0000, XeBufferPlacement::System);

        assert_eq!(plan_ccs_d2h_uc_copy(false, vram, sys, 40), None);
        assert_eq!(plan_ccs_d2h_uc_copy(true, vram, sys, 0), None);
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, sys, CCS_D2H_UC_MAX_BYTES + 4),
            None
        );
        assert_eq!(plan_ccs_d2h_uc_copy(true, vram, sys, 6), None);
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, (0x10_0000_0002, XeBufferPlacement::Vram), sys, 40),
            None
        );
        assert_eq!(
            plan_ccs_d2h_uc_copy(true, vram, (0x10_0020_0002, XeBufferPlacement::System), 40),
            None
        );
        // D2D and H2D must stay on L3-cached paths rather than uncached PCIe D2H.
        assert_eq!(plan_ccs_d2h_uc_copy(true, vram, vram, 4096), None);
        assert_eq!(plan_ccs_d2h_uc_copy(true, sys, vram, 4096), None);
        assert_eq!(plan_ccs_d2h_uc_copy(true, sys, sys, 4096), None);
    }

    #[test]
    fn bcs_interlock_skips_ccs_park_only_for_l3_flushed_vram_waits_and_classifies_d2h() {
        let plain_wait = XeWait {
            vram_va: 0x10_0040_0000,
            value: 1,
            ccs_flushed_l3: false,
        };
        let flushed_wait = XeWait {
            vram_va: 0x10_0040_0040,
            value: 2,
            ccs_flushed_l3: true,
        };
        assert!(!bcs_wait_skips_ccs_park(&[]));
        assert!(!bcs_wait_skips_ccs_park(&[plain_wait]));
        assert!(bcs_wait_skips_ccs_park(&[flushed_wait]));
        assert!(bcs_wait_skips_ccs_park(&[plain_wait, flushed_wait]));

        // Pure BCS D2H (VRAM -> System) does not dirty VRAM, avoiding spurious CCS invalidations.
        assert!(!bcs_copy_writes_vram(XeBufferPlacement::System));
        assert!(bcs_copy_writes_vram(XeBufferPlacement::Vram));

        // Verify CCS cross-engine signal emits full L3/LLC PIPE_CONTROL flush + VRAM/Host stores.
        let mut cmd = Vec::new();
        encode_signal_stores(
            XeEngine::Ccs,
            0x10_0040_0040,
            Some(0x10_0001_0000),
            9,
            true,
            &mut cmd,
        );
        // PipeControl(6) + 2 x MiStoreDataImm(5) = 16 DW; flush_llc bit (DW1 bit 26) must be set.
        assert_eq!(cmd.len(), 16);
        assert_ne!(cmd[1] & (1 << 26), 0);
        assert_eq!(
            u64::from(cmd[7]) | (u64::from(cmd[8]) << 32),
            0x10_0040_0040
        );
        assert_eq!(cmd[9], 9);
        assert_eq!(
            u64::from(cmd[12]) | (u64::from(cmd[13]) << 32),
            0x10_0001_0000
        );
        assert_eq!(cmd[14], 9);
    }
}
