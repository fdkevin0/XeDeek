//! In-order direct `xe.ko` command stream backing `ImmediateList` and `CommandQueue`.
//!
//! Commands are encoded into the open batch of a ring of CPU-visible WC VRAM slots
//! (`[IOH | commands]`), each submitted with one `DRM_IOCTL_XE_EXEC`. Kernels run on a
//! dedicated CCS exec queue; copies and fills run on a dedicated BCS exec queue. Ordering
//! between the two engines uses a per-stream VRAM timeline: every batch ends by writing its
//! stream sequence, and a batch following one on the other engine starts with
//! `MI_SEMAPHORE_WAIT` on it.

use std::time::{Duration, Instant};

use crate::error::{L0Error, L0Result};

use super::backend::{XeBackend, ZERO_CHUNK_BYTES};
use super::device::{XeDevice, XeGen};
use super::dispatch::{
    encode_bcs_blits, encode_ccs_mode_switch, encode_ccs_preamble,
    encode_compute_walker_with_timestamp, encode_fence_and_end, pack_kernel_payload, XeFencePage,
    XeKernelArg,
};
use super::heap::LoadedKernel;
use super::mem::{XeBuffer, XeBufferPlacement};
use super::packets_gen::{MiBatchBufferStart, MiFlushDw, PipeControl};
use super::prebaked::{encode_inline_write_ccs, encode_zero_fill_ccs};
use super::sync::{
    encode_flush_and_store, encode_signal, encode_signal_stores, encode_timestamp, encode_wait,
    XeEngine, XeSignal, XeWait, TS_END_DELTA, XE_HOST_WAIT_TIMEOUT_NS,
};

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
/// Small 8B-aligned fills on CCS stay inline via `MI_STORE_DATA_IMM` (zero BCS engine switch).
pub(crate) const INLINE_CCS_FILL_MAX_BYTES: usize = 4096;
/// Small 8B-aligned H2D writes on CCS stay inline via `MI_STORE_DATA_IMM` (zero BCS switch).
const INLINE_CCS_H2D_MAX_BYTES: usize = 8192;
/// Bounded userspace spin before falling back to `DRM_IOCTL_XE_WAIT_USER_FENCE`.
const STREAM_SPIN_BUDGET: Duration = Duration::from_micros(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CcsState {
    has_dpas: bool,
    large_grf: bool,
    disable_eu_fusion: bool,
}

impl CcsState {
    const fn tuple(self) -> (bool, bool, bool) {
        (self.has_dpas, self.large_grf, self.disable_eu_fusion)
    }
}

struct EngineQueue {
    device: XeDevice,
    queue_id: u32,
    fence: XeFencePage,
    last_seq: u64,
}

impl EngineQueue {
    fn create(device: &XeDevice, engine: XeEngine) -> L0Result<Self> {
        let info = device.info();
        let instance = match engine {
            XeEngine::Ccs => info.compute_engines().first().copied(),
            XeEngine::Bcs => info.copy_engines().first().copied(),
        }
        .ok_or_else(|| L0Error::InvalidArgument(format!("device has no {engine:?} engine")))?;
        let queue_id = device.create_exec_queue(&[instance], 0)?;
        match XeFencePage::new(device) {
            Ok(fence) => Ok(Self {
                device: device.clone(),
                queue_id,
                fence,
                last_seq: 0,
            }),
            Err(err) => {
                let _ = device.destroy_exec_queue(queue_id);
                Err(err)
            }
        }
    }

    fn wait(&self, seq: u64) -> L0Result<()> {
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

    fn is_idle(&self) -> bool {
        self.last_seq == 0 || self.fence.completed_seq() >= self.last_seq
    }

    fn wait_idle(&self) -> L0Result<()> {
        self.wait(self.last_seq)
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
        let _ = self.wait(self.last_seq);
        let _ = self.device.destroy_exec_queue(self.queue_id);
    }
}

struct BatchSlot {
    bo: XeBuffer,
    busy: Option<(XeEngine, u64)>,
}

struct OpenBatch {
    engine: XeEngine,
    slot: usize,
    ioh_base_va: u64,
    cmd: Vec<u32>,
    ioh: Vec<u8>,
    ccs_state: Option<CcsState>,
}

impl OpenBatch {
    fn push_ioh(&mut self, bytes: &[u8]) -> u32 {
        let off = self.ioh.len();
        self.ioh.extend_from_slice(bytes);
        self.ioh.resize(self.ioh.len().next_multiple_of(64), 0);
        off as u32
    }
}

/// In-order direct `xe.ko` command stream (one per `ImmediateList` / `CommandQueue`).
pub(crate) struct XeStreamQueue {
    device: XeDevice,
    // Engine queues drop (draining their last batch) before the slot BOs below are released.
    ccs: Option<EngineQueue>,
    bcs: Option<EngineQueue>,
    home: XeEngine,
    instruction_base_va: u64,
    private_scratch_va: u64,
    zero_chunk_va: u64,
    open: Option<OpenBatch>,
    cmd_scratch: Vec<u32>,
    ioh_scratch: Vec<u8>,
    slots: Vec<BatchSlot>,
    next_slot: usize,
    handoff: XeBuffer,
    handoff_seq: u64,
    last_submitted: Option<XeEngine>,
}

impl XeStreamQueue {
    /// Create a stream whose barriers default to `home` (CCS for compute, BCS for copy lists).
    pub(crate) fn new(backend: &XeBackend, home: XeEngine) -> L0Result<Self> {
        let device = backend.device().clone();
        // Zero-cleared by xe.ko at creation, matching `handoff_seq == 0`.
        let handoff = XeBuffer::alloc_vram(&device, 64)?;
        Ok(Self {
            device,
            ccs: None,
            bcs: None,
            home,
            instruction_base_va: backend.instruction_base_va(),
            private_scratch_va: backend.private_scratch_va(),
            zero_chunk_va: backend.zero_chunk_va(),
            open: None,
            cmd_scratch: Vec::with_capacity(4096),
            ioh_scratch: Vec::with_capacity(64 * 1024),
            slots: Vec::new(),
            next_slot: 0,
            handoff,
            handoff_seq: 0,
            last_submitted: None,
        })
    }

    fn gen(&self) -> XeGen {
        self.device.info().gen
    }

    fn engine_queue(&mut self, engine: XeEngine) -> L0Result<&mut EngineQueue> {
        let slot = match engine {
            XeEngine::Ccs => &mut self.ccs,
            XeEngine::Bcs => &mut self.bcs,
        };
        if slot.is_none() {
            *slot = Some(EngineQueue::create(&self.device, engine)?);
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

    /// Ensure an open batch on `engine` with room for `need_dw` command DWords and `need_ioh` bytes.
    fn begin(
        &mut self,
        engine: XeEngine,
        need_dw: usize,
        need_ioh: usize,
    ) -> L0Result<&mut OpenBatch> {
        if need_ioh + IOH_RESERVED > IOH_REGION_BYTES {
            return Err(L0Error::InvalidArgument(format!(
                "indirect payload {need_ioh} B exceeds batch IOH capacity"
            )));
        }
        let must_rotate = self.open.as_ref().is_some_and(|b| {
            b.engine != engine
                || b.cmd.len() + need_dw + TAIL_RESERVE_DWORDS > CMD_REGION_DWORDS
                || b.ioh.len() + need_ioh > IOH_REGION_BYTES
        });
        if must_rotate {
            self.submit()?;
        }
        if self.open.is_none() {
            self.open_batch(engine)?;
        }
        self.open
            .as_mut()
            .ok_or_else(|| L0Error::InvalidArgument("no open batch".into()))
    }

    fn open_batch(&mut self, engine: XeEngine) -> L0Result<()> {
        self.engine_queue(engine)?;
        let idx = self.next_slot;
        self.next_slot = (idx + 1) % MAX_SLOTS;
        if idx == self.slots.len() {
            self.slots.push(BatchSlot {
                bo: XeBuffer::alloc_vram_mappable(&self.device, SLOT_BYTES)?,
                busy: None,
            });
        } else if let Some((busy_engine, seq)) = self.slots[idx].busy.take() {
            self.wait_engine_seq(busy_engine, seq)?;
        }
        let mut cmd = std::mem::take(&mut self.cmd_scratch);
        cmd.clear();
        if self.last_submitted.is_some_and(|e| e != engine) {
            if self.home == XeEngine::Ccs && engine == XeEngine::Bcs {
                // Drain our CCS queue on CPU instead of parking the shared physical BCS0
                // engine in a `MI_SEMAPHORE_WAIT(CCS)` spin that starves dedicated copy lists.
                if let Some(ccs) = self.ccs.as_ref() {
                    ccs.wait_idle()?;
                }
            } else {
                let wait = XeWait {
                    vram_va: self.handoff.gpu_va(),
                    value: self.handoff_seq,
                };
                encode_wait(self.gen(), engine, &wait, &mut cmd);
            }
        }
        let mut ioh = std::mem::take(&mut self.ioh_scratch);
        ioh.clear();
        ioh.resize(IOH_RESERVED, 0);
        self.open = Some(OpenBatch {
            engine,
            slot: idx,
            ioh_base_va: self.slots[idx].bo.gpu_va(),
            cmd,
            ioh,
            ccs_state: None,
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
        self.handoff_seq += 1;
        encode_flush_and_store(
            batch.engine,
            self.handoff.gpu_va(),
            None,
            self.handoff_seq,
            &mut batch.cmd,
        );
        let slot = &mut self.slots[batch.slot];
        let q = match batch.engine {
            XeEngine::Ccs => self.ccs.as_mut(),
            XeEngine::Bcs => self.bcs.as_mut(),
        }
        .ok_or_else(|| L0Error::InvalidArgument("engine queue missing".into()))?;
        let res = q.submit_slot(slot, batch.engine, &batch.ioh, &mut batch.cmd);
        self.cmd_scratch = batch.cmd;
        self.ioh_scratch = batch.ioh;
        res?;
        self.last_submitted = Some(batch.engine);
        Ok(())
    }

    /// Submit the open batch and block until every submitted batch has retired.
    pub(crate) fn synchronize(&mut self) -> L0Result<()> {
        self.submit()?;
        for q in [self.ccs.as_ref(), self.bcs.as_ref()].into_iter().flatten() {
            q.wait_idle()?;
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
        let need = LAUNCH_DWORDS + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS;
        let b = self.begin(XeEngine::Ccs, need, payload.ioh_bytes.len())?;
        for w in wait {
            encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
        }
        let ioh_offset = b.push_ioh(&payload.ioh_bytes);
        let env = &kernel.ze_info.execution_env;
        // Keep EU fusion disabled for the rest of the batch once any kernel requires it, avoiding
        // mid-batch CFE_STATE front-end drains.
        let state = CcsState {
            has_dpas: env.has_dpas,
            large_grf: env.grf_count > 128,
            disable_eu_fusion: env.require_disable_eufusion
                || b.ccs_state.is_some_and(|s| s.disable_eu_fusion),
        };
        match b.ccs_state {
            None => encode_ccs_preamble(
                gen,
                instruction_base_va,
                b.ioh_base_va,
                state.has_dpas,
                state.large_grf,
                state.disable_eu_fusion,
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
        if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
            encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
        }
        let end_ts = signal.and_then(|s| s.timestamp_va.map(|ts| ts + TS_END_DELTA));
        encode_compute_walker_with_timestamp(
            gen,
            kernel,
            &payload,
            ioh_offset,
            group_size,
            group_count,
            end_ts,
            false,
            &mut b.cmd,
        );
        if let Some(sig) = signal {
            encode_signal_stores(
                XeEngine::Ccs,
                sig.vram_va,
                Some(sig.host_va),
                sig.value,
                sig.timestamp_va.is_none(),
                &mut b.cmd,
            );
        }
        Ok(())
    }

    /// Append an H2D copy, keeping small 8B-aligned uploads inline on CCS to avoid BCS0 handoffs.
    pub(crate) fn copy_h2d(
        &mut self,
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        src_bytes: &[u8],
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let len = src_bytes.len();
        let inline_ccs = len > 0
            && len <= INLINE_CCS_H2D_MAX_BYTES
            && wait.is_empty()
            && dst.0.is_multiple_of(8)
            && len.is_multiple_of(8)
            && self.home == XeEngine::Ccs
            && self.open.as_ref().is_none_or(|b| b.engine == XeEngine::Ccs)
            && self.bcs.as_ref().is_none_or(EngineQueue::is_idle);
        if inline_ccs {
            let need = (len / 8) * 5 + 6 + SIGNAL_DWORDS + 8;
            let b = self.begin(XeEngine::Ccs, need, 0)?;
            if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
                encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
            }
            encode_inline_write_ccs(dst.0, src_bytes, &mut b.cmd)?;
            if let Some(sig) = signal {
                encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
            }
            return Ok(());
        }
        self.copy(dst, src, len, signal, wait)
    }

    /// Append a linear copy on BCS.
    pub(crate) fn copy(
        &mut self,
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        len: usize,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let blits = len / (64 * 1024 * 1024) + 4;
        let need = blits * BLIT_DWORDS + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 16;
        let gen = self.gen();
        let b = self.begin(XeEngine::Bcs, need, 0)?;
        bcs_op(gen, b, signal, wait, |out| {
            encode_bcs_blits(gen, src.0, src.1, dst.0, dst.1, len, out)
        })
    }

    /// Append a zero fill of `[dst_va, dst_va + len)`.
    ///
    /// Small 8-byte-aligned fills (`<= 4 KiB`) on a CCS stream stay inline via `MI_STORE_DATA_IMM`
    /// to avoid a BCS engine switch; larger or unaligned fills use chunked BCS block copies from
    /// the zeroed VRAM chunk.
    pub(crate) fn fill_zero(
        &mut self,
        dst_va: u64,
        len: usize,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let inline_ccs = len <= INLINE_CCS_FILL_MAX_BYTES
            && dst_va.is_multiple_of(8)
            && len.is_multiple_of(8)
            && self.home == XeEngine::Ccs
            && self.open.as_ref().is_none_or(|b| b.engine == XeEngine::Ccs);
        let gen = self.gen();
        if inline_ccs {
            let need = (len / 8) * 5 + 6 + wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
            let b = self.begin(XeEngine::Ccs, need, 0)?;
            for w in wait {
                encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
            }
            if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
                encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
            }
            encode_zero_fill_ccs(dst_va, len, &mut b.cmd)?;
            if let Some(sig) = signal {
                encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
            }
            return Ok(());
        }
        let zero_va = self.zero_chunk_va;
        let mut done = 0usize;
        while done < len {
            let piece = (len - done).min(FILL_BYTES_PER_BATCH);
            let last = done + piece == len;
            let chunks = piece.div_ceil(ZERO_CHUNK_BYTES);
            let need = chunks * BLITS_PER_CHUNK * BLIT_DWORDS + wait.len() * WAIT_DWORDS + 64;
            let b = self.begin(XeEngine::Bcs, need, 0)?;
            let waits = if done == 0 { wait } else { &[] };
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

    /// Append an execution/memory barrier on the open engine (or the stream's home engine).
    pub(crate) fn barrier(&mut self, signal: Option<&XeSignal>, wait: &[XeWait]) -> L0Result<()> {
        let engine = self.open.as_ref().map_or(self.home, |b| b.engine);
        let gen = self.gen();
        let need = wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
        let b = self.begin(engine, need, 0)?;
        for w in wait {
            encode_wait(gen, engine, w, &mut b.cmd);
        }
        match engine {
            XeEngine::Ccs => PipeControl {
                hdc_pipeline_flush_enable: true,
                untyped_data_port_cache_flush_enable: true,
                command_streamer_stall_enable: true,
                ..Default::default()
            }
            .emit(&mut b.cmd),
            XeEngine::Bcs => MiFlushDw::default().emit(&mut b.cmd),
        }
        if let Some(sig) = signal {
            encode_signal(engine, sig, &mut b.cmd);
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
        let need = wait.len() * WAIT_DWORDS + SIGNAL_DWORDS + 8;
        let b = self.begin(XeEngine::Ccs, need, 0)?;
        for w in wait {
            encode_wait(gen, XeEngine::Ccs, w, &mut b.cmd);
        }
        if let Some(ts) = signal.and_then(|s| s.timestamp_va) {
            encode_timestamp(XeEngine::Ccs, ts, &mut b.cmd);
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
        if let Some(sig) = signal {
            encode_signal(XeEngine::Ccs, sig, &mut b.cmd);
        }
        Ok(())
    }
}

impl Drop for XeStreamQueue {
    fn drop(&mut self) {
        let _ = self.synchronize();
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
