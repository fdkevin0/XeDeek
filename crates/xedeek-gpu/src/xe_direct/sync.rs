//! Event slots and synchronization packet encoders for the direct `xe.ko` backend.
//!
//! Each event owns a 64-byte host-coherent slot (`[fence: u64, start_tick: u64, end_tick: u64]`)
//! for host polling and kernel timestamps, plus a VRAM timeline qword that other queues poll with
//! `MI_SEMAPHORE_WAIT` (never host memory over PCIe). Signals write a monotonically increasing
//! per-event target value, so a host `reset()` never races an in-flight GPU write.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::error::{L0Error, L0Result};

use super::device::{XeDevice, XeGen};
use super::mem::XeBuffer;
use super::packets_gen::{MiFlushDw, MiSemaphoreWait, MiStoreDataImm, PipeControl};
use super::packets_gen20 as xe2;

/// Byte stride between independent event slots (one cache line).
pub(crate) const EVENT_SLOT_STRIDE: usize = 64;
const TS_START_OFFSET: u64 = 8;
const TS_END_OFFSET: u64 = 16;
/// Host wait timeout before reporting a hung GPU (`WAIT_USER_FENCE`).
pub(crate) const XE_HOST_WAIT_TIMEOUT_NS: i64 = 30_000_000_000;
/// Bounded userspace spin before falling back to adaptive polling (covers single-token
/// decode ops including ~2.7 ms `lm_head` without sleep-overshoot jitter while still sleeping
/// with ~0% CPU during long prefill batches).
const EVENT_HOST_SPIN_BUDGET: Duration = Duration::from_millis(5);

/// GPU engine class a command is encoded for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XeEngine {
    /// Compute command streamer.
    Ccs,
    /// Blitter copy engine.
    Bcs,
}

/// Signal target: host fence qword, VRAM timeline qword, value, and optional timestamp pair.
#[derive(Debug, Clone, Copy)]
pub(crate) struct XeSignal {
    pub(crate) host_va: u64,
    pub(crate) vram_va: u64,
    pub(crate) value: u64,
    pub(crate) timestamp_va: Option<u64>,
}

/// GPU-side wait on a VRAM timeline qword reaching `value`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct XeWait {
    pub(crate) vram_va: u64,
    pub(crate) value: u64,
    /// `true` when the signaling CCS command already emitted a full L3/LLC flush to GDDR6
    /// before writing `vram_va`, so a waiting BCS batch needs no host-side CCS ring park.
    pub(crate) ccs_flushed_l3: bool,
}

/// Backing storage for one `EventPool`.
pub(crate) struct XeEventSlots {
    host: XeBuffer,
    vram: XeBuffer,
    timestamps: bool,
}

impl XeEventSlots {
    pub(crate) fn new(device: &XeDevice, capacity: u32, timestamps: bool) -> L0Result<Self> {
        let bytes = capacity as usize * EVENT_SLOT_STRIDE;
        let mut host = XeBuffer::alloc_host(device, bytes)?;
        host.as_mut_slice()
            .ok_or_else(|| L0Error::InvalidArgument("event host BO is not CPU-mapped".into()))?
            .fill(0);
        // Freshly created xe.ko VRAM BOs are zero-cleared, matching every event's initial target 1.
        let vram = XeBuffer::alloc_vram(device, bytes)?;
        Ok(Self {
            host,
            vram,
            timestamps,
        })
    }

    fn host_word(&self, index: u32, offset: u64) -> &AtomicU64 {
        let base = self.host.cpu_ptr().unwrap_or(std::ptr::null_mut());
        // SAFETY: `host` is CPU-mapped for its lifetime (checked in `new`), `index < capacity`
        // is guaranteed by `EventPool::create_event`, and every word is 8-byte aligned.
        unsafe {
            &*base
                .add(index as usize * EVENT_SLOT_STRIDE + offset as usize)
                .cast::<AtomicU64>()
        }
    }

    /// Current GPU-written fence value of slot `index`.
    pub(crate) fn host_value(&self, index: u32) -> u64 {
        self.host_word(index, 0).load(Ordering::Acquire)
    }

    pub(crate) fn signal(&self, index: u32, value: u64) -> XeSignal {
        let off = (index as usize * EVENT_SLOT_STRIDE) as u64;
        XeSignal {
            host_va: self.host.gpu_va() + off,
            vram_va: self.vram.gpu_va() + off,
            value,
            timestamp_va: self
                .timestamps
                .then(|| self.host.gpu_va() + off + TS_START_OFFSET),
        }
    }

    pub(crate) fn wait(&self, index: u32, value: u64, ccs_flushed_l3: bool) -> XeWait {
        XeWait {
            vram_va: self.vram.gpu_va() + (index as usize * EVENT_SLOT_STRIDE) as u64,
            value,
            ccs_flushed_l3,
        }
    }

    /// Raw `(start_tick, end_tick)` written by the GPU for slot `index`.
    pub(crate) fn timestamps(&self, index: u32) -> L0Result<(u64, u64)> {
        if !self.timestamps {
            return Err(L0Error::InvalidArgument(
                "event was not created from a kernel-timestamp pool".into(),
            ));
        }
        Ok((
            self.host_word(index, TS_START_OFFSET)
                .load(Ordering::Acquire),
            self.host_word(index, TS_END_OFFSET).load(Ordering::Acquire),
        ))
    }

    /// Spin briefly on the host-coherent fence word, then back off with short sleeps until
    /// slot `index` reaches `value` or `XE_HOST_WAIT_TIMEOUT_NS` expires.
    ///
    /// Persistent CCS rings signal events mid-batch via `MI_STORE_DATA_IMM` without retiring a
    /// KMD user fence, so polling coherent WB Host SYSMEM works identically for both persistent
    /// ring submissions and standalone batches with zero PCIe read traffic.
    pub(crate) fn wait_host(&self, index: u32, value: u64) -> L0Result<()> {
        let start = Instant::now();
        loop {
            if self.host_value(index) >= value {
                return Ok(());
            }
            if start.elapsed() >= EVENT_HOST_SPIN_BUDGET {
                break;
            }
            std::hint::spin_loop();
        }
        let timeout = Duration::from_nanos(XE_HOST_WAIT_TIMEOUT_NS as u64);
        let mut sleep_us = 50u64;
        loop {
            if self.host_value(index) >= value {
                return Ok(());
            }
            if start.elapsed() >= timeout {
                return Err(L0Error::Io(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "xe_direct event slot {index} timed out waiting for {value} \
                         (observed {})",
                        self.host_value(index)
                    ),
                )));
            }
            std::thread::sleep(Duration::from_micros(sleep_us));
            sleep_us = (sleep_us * 2).min(250);
        }
    }
}

/// Byte offset of the end timestamp relative to `XeSignal::timestamp_va` (`start_tick`).
pub(crate) const TS_END_DELTA: u64 = TS_END_OFFSET - TS_START_OFFSET;

/// Encode a GPU timestamp write (`PIPE_CONTROL` / `MI_FLUSH_DW` post-sync `WriteTimestamp`).
pub(crate) fn encode_timestamp(engine: XeEngine, va: u64, out: &mut Vec<u32>) {
    match engine {
        XeEngine::Ccs => PipeControl {
            command_streamer_stall_enable: true,
            post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_TIMESTAMP,
            destination_address_type: PipeControl::DAT_PPGTT,
            address: va,
            ..Default::default()
        }
        .emit(out),
        XeEngine::Bcs => MiFlushDw {
            post_sync_operation: MiFlushDw::POST_SYNC_OPERATION_WRITE_TIMESTAMP,
            destination_address_type: MiFlushDw::DAT_PPGTT,
            address: va,
            ..Default::default()
        }
        .emit(out),
    }
}

/// Encode an end-of-work flush to memory (when `flush_memory` is `true`) followed by writes of
/// `value` into `vram_va` and (optionally) `host_va`.
pub(crate) fn encode_signal_stores(
    engine: XeEngine,
    vram_va: u64,
    host_va: Option<u64>,
    value: u64,
    flush_memory: bool,
    out: &mut Vec<u32>,
) {
    match engine {
        XeEngine::Ccs => {
            if flush_memory {
                encode_ccs_full_flush(out);
            }
            for va in std::iter::once(vram_va).chain(host_va) {
                MiStoreDataImm {
                    dword_length: 3,
                    force_write_completion_check: true,
                    store_qword: 1,
                    address: va,
                    immediate_data: value,
                    ..Default::default()
                }
                .emit(out);
            }
        }
        XeEngine::Bcs => {
            for va in std::iter::once(vram_va).chain(host_va) {
                MiFlushDw {
                    flush_llc: flush_memory,
                    post_sync_operation: MiFlushDw::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
                    destination_address_type: MiFlushDw::DAT_PPGTT,
                    address: va,
                    immediate_data: value,
                    ..Default::default()
                }
                .emit(out);
            }
        }
    }
}

/// Encode an event signal (end timestamp if profiled, then flush + fence writes).
///
/// Timestamp events on CCS skip mid-batch `flush_llc` so two-stage profiled ops stay L3-hot
/// between stages; end-of-batch submission still emits a full `flush_llc`.
pub(crate) fn encode_signal(engine: XeEngine, sig: &XeSignal, out: &mut Vec<u32>) {
    if let Some(ts) = sig.timestamp_va {
        encode_timestamp(engine, ts + TS_END_DELTA, out);
    }
    let flush_memory = engine == XeEngine::Bcs || sig.timestamp_va.is_none();
    encode_signal_stores(
        engine,
        sig.vram_va,
        Some(sig.host_va),
        sig.value,
        flush_memory,
        out,
    );
}

/// Low-level encoder for VRAM-local `MI_SEMAPHORE_WAIT` (`*vram_va >= target_val`, PPGTT).
pub(crate) fn encode_vram_semaphore_wait_va(
    gen: XeGen,
    vram_va: u64,
    target_val: u32,
    out: &mut Vec<u32>,
) {
    match gen {
        XeGen::Gen125 => MiSemaphoreWait {
            compare_operation: MiSemaphoreWait::COMPARE_SAD_GREATER_THAN_OR_EQUAL_SDD,
            wait_mode: MiSemaphoreWait::WAIT_MODE_POLLING_MODE,
            memory_type: MiSemaphoreWait::MEMORY_TYPE_PER_PROCESS_GRAPHICS_ADDRESS,
            semaphore_data_dword: target_val,
            semaphore_address: vram_va,
            ..Default::default()
        }
        .emit(out),
        // Xe2 grows the packet to 5 DWs (trailing `Wait Token Number` DW).
        XeGen::Xe2 => xe2::MiSemaphoreWait {
            compare_operation: xe2::MiSemaphoreWait::COMPARE_SAD_GREATER_THAN_OR_EQUAL_SDD,
            wait_mode: xe2::MiSemaphoreWait::WAIT_MODE_POLLING_MODE,
            memory_type: xe2::MiSemaphoreWait::MEMORY_TYPE_PER_PROCESS_GRAPHICS_ADDRESS,
            semaphore_data_dword: target_val,
            semaphore_address: vram_va,
            ..Default::default()
        }
        .emit(out),
    }
}

/// Encode `MI_SEMAPHORE_WAIT` on a VRAM timeline qword; on CCS also invalidate caches so
/// subsequent kernels observe memory written by the signaling engine.
pub(crate) fn encode_wait(gen: XeGen, engine: XeEngine, wait: &XeWait, out: &mut Vec<u32>) {
    // MI_SEMAPHORE_WAIT compares the low dword; targets stay far below 2^32 per event/stream.
    encode_vram_semaphore_wait_va(gen, wait.vram_va, wait.value as u32, out);
    if engine == XeEngine::Ccs {
        PipeControl {
            command_streamer_stall_enable: true,
            dc_flush_enable: true,
            hdc_pipeline_flush_enable: true,
            untyped_data_port_cache_flush_enable: true,
            state_cache_invalidation_enable: true,
            constant_cache_invalidation_enable: true,
            texture_cache_invalidation_enable: true,
            l3_read_only_cache_invalidation_enable: true,
            ..Default::default()
        }
        .emit(out);
    }
}

/// Emit only the VRAM timeline store for a CCS signal whose host fence write was already
/// folded into the post-walker `PIPE_CONTROL`.
pub(crate) fn encode_ccs_vram_signal_store(sig: &XeSignal, out: &mut Vec<u32>) {
    MiStoreDataImm {
        dword_length: 3,
        force_write_completion_check: false,
        store_qword: 1,
        address: sig.vram_va,
        immediate_data: sig.value,
        ..Default::default()
    }
    .emit(out);
}

/// Emit VRAM + Host signal stores without CS completion-check stalls after an already-emitted
/// post-walker `PIPE_CONTROL(hdc + untyped_dp + cs_stall)`.
pub(crate) fn encode_ccs_signal_stores_posted(sig: &XeSignal, out: &mut Vec<u32>) {
    for va in [sig.vram_va, sig.host_va] {
        MiStoreDataImm {
            dword_length: 3,
            force_write_completion_check: false,
            store_qword: 1,
            address: va,
            immediate_data: sig.value,
            ..Default::default()
        }
        .emit(out);
    }
}

/// Full CCS flush to memory (L3 + LLC) required before host or cross-engine visibility.
pub(crate) fn encode_ccs_full_flush(out: &mut Vec<u32>) {
    PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: true,
        pipe_control_flush_enable: true,
        command_streamer_stall_enable: true,
        flush_llc: true,
        ..Default::default()
    }
    .emit(out);
}

/// Flush and invalidate GPU L3/DC/RO caches before a persistent-ring CCS kernel reads
/// CPU-written Host SYSMEM (`PinnedHostBuffer` / SVM) without a KMD `DRM_IOCTL_XE_EXEC` prologue.
pub(crate) fn encode_ccs_sysmem_read_invalidate(out: &mut Vec<u32>) {
    PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: true,
        pipe_control_flush_enable: true,
        command_streamer_stall_enable: true,
        flush_llc: true,
        state_cache_invalidation_enable: true,
        constant_cache_invalidation_enable: true,
        texture_cache_invalidation_enable: true,
        l3_read_only_cache_invalidation_enable: true,
        ..Default::default()
    }
    .emit(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_and_signal_encoders_target_requested_addresses() {
        let sig = XeSignal {
            host_va: 0x10_0000_1000,
            vram_va: 0x10_0020_0000,
            value: 7,
            timestamp_va: Some(0x10_0000_1008),
        };
        let mut ccs = Vec::new();
        encode_signal(XeEngine::Ccs, &sig, &mut ccs);
        // PIPE_CONTROL(ts, 6) + 2 x MI_STORE_DATA_IMM(5) (no mid-batch flush_llc for timestamps).
        assert_eq!(ccs.len(), 6 + 5 + 5);
        assert_eq!(
            (ccs[1] >> 14) & 0x3,
            PipeControl::POST_SYNC_OPERATION_WRITE_TIMESTAMP
        );
        assert_eq!(
            u64::from(ccs[2]) | (u64::from(ccs[3]) << 32),
            0x10_0000_1010
        );
        assert_eq!(u64::from(ccs[7]) | (u64::from(ccs[8]) << 32), sig.vram_va);
        assert_eq!(u64::from(ccs[12]) | (u64::from(ccs[13]) << 32), sig.host_va);
        assert_eq!(ccs[14], 7);

        let mut bcs = Vec::new();
        encode_signal(XeEngine::Bcs, &sig, &mut bcs);
        // MI_FLUSH_DW(ts) + 2 x MI_FLUSH_DW(imm), 5 DW each.
        assert_eq!(bcs.len(), 15);
        assert_eq!(
            (bcs[0] >> 14) & 0x3,
            MiFlushDw::POST_SYNC_OPERATION_WRITE_TIMESTAMP
        );
        assert_eq!(
            u64::from(bcs[1]) | (u64::from(bcs[2]) << 32),
            0x10_0000_1010
        );
        assert_eq!(
            (bcs[5] >> 14) & 0x3,
            MiFlushDw::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA
        );
        assert_eq!(bcs[13], 7);
    }

    #[test]
    fn ccs_wait_polls_vram_then_invalidates_caches() {
        let mut out = Vec::new();
        encode_wait(
            XeGen::Gen125,
            XeEngine::Ccs,
            &XeWait {
                vram_va: 0x10_0040_0000,
                value: 3,
                ccs_flushed_l3: false,
            },
            &mut out,
        );
        assert_eq!(out.len(), 4 + 6);
        assert_eq!(out[1], 3);
        assert_eq!(
            u64::from(out[2]) | (u64::from(out[3]) << 32),
            0x10_0040_0000
        );
        let mut bcs = Vec::new();
        encode_wait(
            XeGen::Gen125,
            XeEngine::Bcs,
            &XeWait {
                vram_va: 0x10_0040_0000,
                value: 3,
                ccs_flushed_l3: true,
            },
            &mut bcs,
        );
        assert_eq!(bcs.len(), 4);
    }

    #[test]
    fn xe2_semaphore_wait_is_five_dwords_with_same_header_fields() {
        let mut out = Vec::new();
        encode_vram_semaphore_wait_va(XeGen::Xe2, 0x10_0040_0000, 3, &mut out);
        // MI opcode 28, polling mode, compare `>=`, DWord Length 3 (5 DW total).
        assert_eq!(
            out,
            [
                (28 << 23) | (1 << 15) | (1 << 12) | 3,
                3,
                0x0040_0000,
                0x10,
                0
            ]
        );
    }
}
