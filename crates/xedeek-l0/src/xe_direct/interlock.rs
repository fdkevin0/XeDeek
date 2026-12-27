//! VRAM-to-VRAM `CCS ↔ BCS` hardware timeline interlock primitives.
//!
//! **CRITICAL HARDWARE INVARIANT**: `MI_SEMAPHORE_WAIT` is strictly confined to
//! **VRAM-local** GPU addresses backed by [`XeVramTimeline`] (never polling CPU/SYSMEM
//! over PCIe, which is a TDR anti-pattern). GPU→CPU completion still uses
//! `MI_STORE_DATA_IMM` + `DRM_IOCTL_XE_WAIT_USER_FENCE` exclusively.

use crate::error::{L0Error, L0Result};

use super::device::{XeDevice, DEFAULT_WAIT_TIMEOUT_NS};
use super::dispatch::{encode_fence_and_end, XeFencePage};
use super::mem::{XeBuffer, XeBufferPlacement};
use super::packets_gen::{MiFlushDw, MiSemaphoreWait, MiStoreDataImm, PipeControl};

/// Cacheline stride (`64 B`) separating independent VRAM timeline slots to avoid false sharing.
pub const VRAM_TIMELINE_SLOT_STRIDE: usize = 64;
/// Number of independent 64-byte-aligned timeline slots inside one `64 KiB` VRAM BO.
pub const VRAM_TIMELINE_MAX_SLOTS: usize = 1024;

/// Strictly VRAM-local timeline semaphore table for GPU-to-GPU (`CCS ↔ BCS`) hardware interlocks.
///
/// Enforces at construction time that the backing BO resides in [`XeBufferPlacement::Vram`],
/// making it structurally impossible to emit `MI_SEMAPHORE_WAIT` against host SYSMEM.
pub struct XeVramTimeline {
    bo: XeBuffer,
}

impl XeVramTimeline {
    /// Allocate a `64 KiB` CPU-visible VRAM timeline buffer initialized to zero.
    pub fn new(device: &XeDevice) -> L0Result<Self> {
        let mut bo = XeBuffer::alloc_vram_mappable(
            device,
            VRAM_TIMELINE_MAX_SLOTS * VRAM_TIMELINE_SLOT_STRIDE,
        )?;
        if bo.placement() != XeBufferPlacement::Vram {
            return Err(L0Error::InvalidArgument(
                "XeVramTimeline backing buffer must reside in VRAM".into(),
            ));
        }
        bo.write_bytes(0, &[0u8; 4096])?;
        Ok(Self { bo })
    }

    /// Return the strictly VRAM-local GPU virtual address for timeline `slot` (`0..1024`).
    pub fn slot_gpu_va(&self, slot: usize) -> L0Result<u64> {
        if slot >= VRAM_TIMELINE_MAX_SLOTS {
            return Err(L0Error::InvalidArgument(format!(
                "VRAM timeline slot {slot} >= max {VRAM_TIMELINE_MAX_SLOTS}"
            )));
        }
        Ok(self.bo.gpu_va() + (slot * VRAM_TIMELINE_SLOT_STRIDE) as u64)
    }

    /// Zero the first `num_slots` timeline slots via CPU WC writes before starting a wave loop.
    pub fn reset_slots(&mut self, num_slots: usize) -> L0Result<()> {
        if num_slots > VRAM_TIMELINE_MAX_SLOTS {
            return Err(L0Error::InvalidArgument(format!(
                "reset_slots {num_slots} exceeds max {VRAM_TIMELINE_MAX_SLOTS}"
            )));
        }
        let zero = 0u64.to_le_bytes();
        for slot in 0..num_slots {
            self.bo
                .write_bytes(slot * VRAM_TIMELINE_SLOT_STRIDE, &zero)?;
        }
        super::dispatch::cpu_wc_store_fence();
        Ok(())
    }
}

/// Encode `MI_SEMAPHORE_WAIT` (`*vram_slot >= target_val`, PPGTT polling mode) strictly on
/// a VRAM-local address owned by [`XeVramTimeline`].
pub fn encode_vram_semaphore_wait(
    timeline: &XeVramTimeline,
    slot: usize,
    target_val: u32,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    let va = timeline.slot_gpu_va(slot)?;
    encode_vram_semaphore_wait_va(va, target_val, out);
    Ok(())
}

/// Low-level encoder for VRAM-local `MI_SEMAPHORE_WAIT` (`*vram_va >= target_val`, PPGTT).
pub(crate) fn encode_vram_semaphore_wait_va(vram_va: u64, target_val: u32, out: &mut Vec<u32>) {
    MiSemaphoreWait {
        compare_operation: MiSemaphoreWait::COMPARE_SAD_GREATER_THAN_OR_EQUAL_SDD,
        wait_mode: MiSemaphoreWait::WAIT_MODE_POLLING_MODE,
        memory_type: MiSemaphoreWait::MEMORY_TYPE_PER_PROCESS_GRAPHICS_ADDRESS,
        semaphore_data_dword: target_val,
        semaphore_address: vram_va,
        ..Default::default()
    }
    .emit(out);
}

/// Encode BCS post-copy flush + VRAM timeline signal (`MI_FLUSH_DW` with immediate QWord write).
pub fn encode_vram_signal_bcs(
    timeline: &XeVramTimeline,
    slot: usize,
    value: u32,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    let va = timeline.slot_gpu_va(slot)?;
    encode_vram_signal_bcs_va(va, value, out);
    Ok(())
}

/// Low-level encoder for BCS `MI_FLUSH_DW` post-sync immediate write to a VRAM timeline slot.
pub(crate) fn encode_vram_signal_bcs_va(vram_va: u64, value: u32, out: &mut Vec<u32>) {
    MiFlushDw {
        flush_llc: true,
        post_sync_operation: MiFlushDw::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
        destination_address_type: MiFlushDw::DAT_PPGTT,
        address: vram_va,
        immediate_data: u64::from(value),
        ..Default::default()
    }
    .emit(out);
}

/// Encode CCS post-compute full cache flush (`PIPE_CONTROL`) + VRAM timeline signal
/// (`MI_STORE_DATA_IMM`).
pub fn encode_vram_signal_ccs(
    timeline: &XeVramTimeline,
    slot: usize,
    value: u32,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    let va = timeline.slot_gpu_va(slot)?;
    encode_vram_signal_ccs_va(va, value, out);
    Ok(())
}

/// Low-level encoder for CCS `PIPE_CONTROL` + `MI_STORE_DATA_IMM` signal to a VRAM timeline slot.
pub(crate) fn encode_vram_signal_ccs_va(vram_va: u64, value: u32, out: &mut Vec<u32>) {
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
    MiStoreDataImm {
        dword_length: 3,
        force_write_completion_check: true,
        store_qword: 1,
        address: vram_va,
        immediate_data: u64::from(value),
        ..Default::default()
    }
    .emit(out);
}

/// Pre-encoded asynchronous command batch targeting a single exec queue (`CCS` or `BCS`),
/// supporting concurrent submission (`submit_async`) and `WAIT_USER_FENCE` completion (`wait`).
pub struct XeAsyncBatch {
    device: XeDevice,
    queue_id: u32,
    bo: XeBuffer,
    fence_page: XeFencePage,
    cmd_offset: usize,
    fence_imm_byte_offset: usize,
    timeout_ns: i64,
}

impl XeAsyncBatch {
    /// Materialize an async batch from an optional IOH byte prefix plus encoded command DWords.
    ///
    /// Appends `MI_STORE_DATA_IMM` (GPU completion fence) + `MI_BATCH_BUFFER_END` automatically.
    pub fn build(
        device: &XeDevice,
        queue_id: u32,
        ioh_prefix: &[u8],
        mut cmd_dwords: Vec<u32>,
    ) -> L0Result<Self> {
        if queue_id == 0 {
            return Err(L0Error::InvalidArgument(
                "XeAsyncBatch requires a non-zero exec_queue_id".into(),
            ));
        }
        let fence_page = XeFencePage::new(device)?;
        let cmd_offset = ioh_prefix.len().next_multiple_of(64);
        let sdi_start_dw = cmd_dwords.len();
        encode_fence_and_end(fence_page.batch_fence_gpu_va(), 0, &mut cmd_dwords);
        let fence_imm_byte_offset = cmd_offset + (sdi_start_dw + 3) * 4;

        let cmd_bytes: Vec<u8> = cmd_dwords.iter().flat_map(|w| w.to_le_bytes()).collect();
        let total_bytes = cmd_offset + cmd_bytes.len();
        let mut bo = XeBuffer::alloc_vram_mappable(device, total_bytes)?;
        if !ioh_prefix.is_empty() {
            bo.write_bytes(0, ioh_prefix)?;
        }
        bo.write_bytes(cmd_offset, &cmd_bytes)?;

        Ok(Self {
            device: device.clone(),
            queue_id,
            bo,
            fence_page,
            cmd_offset,
            fence_imm_byte_offset,
            timeout_ns: DEFAULT_WAIT_TIMEOUT_NS,
        })
    }

    /// Return the GPU VA of the command buffer entry point inside this batch BO.
    #[must_use]
    pub const fn cmd_gpu_va(&self) -> u64 {
        self.bo.gpu_va() + self.cmd_offset as u64
    }

    /// Submit this batch asynchronously without blocking, returning its completion sequence number.
    pub fn submit_async(&mut self) -> L0Result<u64> {
        let seq = self.fence_page.next_seq();
        self.bo
            .write_bytes(self.fence_imm_byte_offset, &seq.to_le_bytes())?;
        self.fence_page
            .submit_async(&self.device, self.queue_id, self.cmd_gpu_va(), seq)?;
        Ok(seq)
    }

    /// Block until `seq` returned by [`Self::submit_async`] completes on the GPU.
    pub fn wait(&self, seq: u64) -> L0Result<()> {
        self.fence_page
            .wait(&self.device, self.queue_id, seq, self.timeout_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_vram_semaphore_wait_and_ccs_bcs_signals_offline() {
        let vram_va = 0x0000_0010_0040_0000_u64;
        let mut wait_dw = Vec::new();
        encode_vram_semaphore_wait_va(vram_va, 7, &mut wait_dw);
        assert_eq!(wait_dw.len(), 4);
        // Polling mode bit (15) set, PPGTT bit (22) = 0, compare GTE (1) in bits 12..=14.
        assert_ne!(wait_dw[0] & (1 << 15), 0);
        assert_eq!(wait_dw[0] & (1 << 22), 0);
        assert_eq!((wait_dw[0] >> 12) & 0x7, 1);
        assert_eq!(wait_dw[1], 7);
        let addr = u64::from(wait_dw[2]) | (u64::from(wait_dw[3]) << 32);
        assert_eq!(addr, vram_va);

        let mut bcs_sig = Vec::new();
        encode_vram_signal_bcs_va(vram_va, 7, &mut bcs_sig);
        assert_eq!(bcs_sig.len(), 5);
        // Post-sync op = 1 (Write Immediate Data) at bits 14..=15, flush_llc bit 9 set.
        assert_eq!((bcs_sig[0] >> 14) & 0x3, 1);
        assert_ne!(bcs_sig[0] & (1 << 9), 0);
        assert_eq!(bcs_sig[3], 7);

        let mut ccs_sig = Vec::new();
        encode_vram_signal_ccs_va(vram_va + 64, 5, &mut ccs_sig);
        // PipeControl(6) + MiStoreDataImm(5) = 11 DW.
        assert_eq!(ccs_sig.len(), 11);
        assert_eq!(ccs_sig[9], 5);
    }
}
