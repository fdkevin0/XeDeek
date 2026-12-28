//! Bounded-safe Direct Submission Persistent Ring for CCS compute queues.
//!
//! Eliminates per-submit `DRM_IOCTL_XE_EXEC` overhead on the decode hot path by arming
//! a single long-running (`DRM_XE_VM_CREATE_FLAG_LR_MODE`) first-level ring batch in
//! CPU-visible WC VRAM (`PAT = UC`) and chaining submissions via VRAM-local
//! `MI_SEMAPHORE_WAIT` + `MI_BATCH_BUFFER_START`.
//!
//! # Hardware Safety Invariants
//! 1. **VRAM-only polling**: Both the ring buffer and the Doorbell QWord reside strictly
//!    in CPU-visible WC VRAM (`XeBufferPlacement::Vram`, `PAT = UC`), enforced by
//!    [`VramDoorbellAddr`]. `MI_SEMAPHORE_WAIT` NEVER polls Host SYSMEM over PCIe.
//! 2. **Coherent host mailbox**: GPU completion sequence writes target WB Host SYSMEM
//!    via `PIPE_CONTROL` (`POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA` with `hdc + untyped_dp +
//!    dc_flush + pipe_control_flush + cs_stall`, keeping L3 hot with `flush_llc = false`),
//!    ordering all prior EU/LSC `st.uc` PCIe stores before signaling CPU `sync()` with zero
//!    PCIe read polling.
//! 3. **Bounded park**: Idle inactivity (`XEDEEK_XE_DIRECT_RING_IDLE_MS`, default 100 ms),
//!    BCS engine switches, explicit [`XePersistentRing::park`], doorbell wrap prevention,
//!    and `Drop` all emit `MI_BATCH_BUFFER_END`, ring the doorbell, and await the arming
//!    KMD user fence so the GPU cleanly exits `gt-c0`.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::error::{L0Error, L0Result};

use super::device::{PreVmBindHook, XeDevice, XeGen, VRAM_ALIGN_2MIB, VRAM_MIN_PAGE_64K};
use super::dispatch::{cpu_wc_store_fence, encode_ccs_batch_preamble, CcsCachePolicy, CcsMode};
use super::mem::{XeBuffer, XeBufferPlacement};
use super::packets_gen::{MiBatchBufferEnd, MiBatchBufferStart, PipeControl};
use super::sync::{encode_ccs_full_flush, encode_vram_semaphore_wait_va, XE_HOST_WAIT_TIMEOUT_NS};
use super::uapi::{DrmXeSync, DRM_XE_UFENCE_WAIT_OP_GTE};

/// Number of chained ring slots inside one contiguous `16 MiB` WC VRAM ring BO (`8 x 2 MiB`).
pub const RING_SLOTS: usize = 128;
/// Indirect Object Heap byte capacity per ring slot (`48 KiB`).
pub const RING_SLOT_IOH_BYTES: usize = 48 * 1024;
/// WC VRAM (`PAT = UC`) H2D staging byte capacity per ring slot (`16 KiB`, fits `4 x 4 KiB`
/// per-layer MoE cold uploads per slot with zero Host SYSMEM reads or L3 flushes).
pub const RING_SLOT_STAGE_BYTES: usize = 16 * 1024;
/// Command buffer byte capacity per ring slot (`64 KiB` = `16,384` DWords).
pub const RING_SLOT_CMD_BYTES: usize = 64 * 1024;
/// Command buffer capacity per ring slot in 32-bit DWords.
pub const RING_SLOT_CMD_DWORDS: usize = RING_SLOT_CMD_BYTES / 4;
/// Total bytes per ring slot (`128 KiB`: `[IOH (48K) | H2D_STAGE (16K) | CMD (64K)]`).
pub const RING_SLOT_BYTES: usize =
    RING_SLOT_IOH_BYTES + RING_SLOT_STAGE_BYTES + RING_SLOT_CMD_BYTES;
/// Total contiguous ring BO size (`16 MiB`, exact `8 x 2 MiB` huge pages).
pub const RING_BO_BYTES: usize = RING_SLOTS * RING_SLOT_BYTES;
/// Reserved prefix at the start of every slot's IOH so `IndirectDataStartAddress` is non-zero.
pub const RING_IOH_RESERVED: usize = 64;
/// Number of `MI_NOOP` DWords (`4 KiB`, one full PPGTT page) emitted between
/// `MI_SEMAPHORE_WAIT` and `PIPE_CONTROL` + `MI_BATCH_BUFFER_START` so DG2's CS command
/// prefetcher cannot cross the 4 KiB page boundary to speculatively fetch a recycled next
/// slot while stalled on the VRAM doorbell.
pub const RING_PREFETCH_NOOP_DWORDS: usize = 1024;
/// Worst-case DWords appended by [`encode_ring_slot_tail`]
/// (`PC(6) + SEM(5) + NOOP(1024) + PC(6) + BBS(3) = 1044 DW`, rounded to 1056).
pub const RING_TAIL_DWORDS: usize = 1056;
/// Park slot command buffer length in DWords (`16 DW = 64 B` cacheline).
pub const RING_PARK_DWORDS: usize = 16;

const DOORBELL_OFFSET: usize = 0;
/// Cacheline-isolated scratch qword inside `doorbell_bo` used as the `PIPE_CONTROL` post-sync
/// write target on slot-transition cache invalidations (matching `xe_ring_ops.c`).
const DOORBELL_SCRATCH_DELTA: u64 = 64;
const DOORBELL_BO_REQUESTED_BYTES: usize = 128;
const MAILBOX_COMPLETED_OFFSET: usize = 0;
const MAILBOX_KMD_FENCE_OFFSET: usize = 8;
const DEFAULT_IDLE_PARK_MS: u64 = 100;
const RING_SPIN_BUDGET: Duration = Duration::from_millis(5);
const RING_WAIT_TIMEOUT: Duration = Duration::from_nanos(XE_HOST_WAIT_TIMEOUT_NS as u64);
const RING_BAN_CHECK_INTERVAL: Duration = Duration::from_millis(50);
const DOORBELL_WRAP_PARK_THRESHOLD: u32 = u32::MAX - 2;

/// Parse `XEDEEK_XE_DIRECT_RING` toggle value (default `true`; `"0"|"false"|"off"|"no"` disable).
#[must_use]
pub fn parse_ring_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no")
    )
}

/// Parse `XEDEEK_XE_DIRECT_RING_IDLE_MS` idle auto-park threshold (`None` disables timer).
#[must_use]
pub fn parse_idle_park_ms(raw: Option<&str>) -> Option<Duration> {
    match raw.map(str::trim) {
        None | Some("") => Some(Duration::from_millis(DEFAULT_IDLE_PARK_MS)),
        Some(v) => match v.parse::<u64>() {
            Ok(0) => None,
            Ok(ms) => Some(Duration::from_millis(ms)),
            Err(_) => Some(Duration::from_millis(DEFAULT_IDLE_PARK_MS)),
        },
    }
}

/// Return `true` when the persistent CCS ring is enabled (`XEDEEK_XE_DIRECT_RING != 0`).
#[must_use]
pub(crate) fn persistent_ring_enabled() -> bool {
    parse_ring_enabled(std::env::var("XEDEEK_XE_DIRECT_RING").ok().as_deref())
}

fn configured_idle_park_timeout() -> Option<Duration> {
    parse_idle_park_ms(
        std::env::var("XEDEEK_XE_DIRECT_RING_IDLE_MS")
            .ok()
            .as_deref(),
    )
}

/// Byte offset of `slot`'s IOH region relative to the ring BO base (`GeneralStateBaseAddress`).
#[inline]
#[must_use]
pub const fn ring_slot_ioh_offset(slot: usize) -> usize {
    slot * RING_SLOT_BYTES
}

/// Byte offset of `slot`'s `16 KiB` WC VRAM H2D staging region relative to the ring BO base.
#[inline]
#[must_use]
pub const fn ring_slot_stage_offset(slot: usize) -> usize {
    slot * RING_SLOT_BYTES + RING_SLOT_IOH_BYTES
}

/// Byte offset of `slot`'s command region relative to the ring BO base.
#[inline]
#[must_use]
pub const fn ring_slot_cmd_offset(slot: usize) -> usize {
    slot * RING_SLOT_BYTES + RING_SLOT_IOH_BYTES + RING_SLOT_STAGE_BYTES
}

/// Wrap-safe successor slot index `(slot + 1) % RING_SLOTS`.
#[inline]
#[must_use]
pub const fn ring_next_slot(slot: usize) -> usize {
    (slot + 1) % RING_SLOTS
}

/// Validated, 8-byte-aligned VRAM GPU virtual address of a persistent ring Doorbell QWord.
///
/// Enforces at construction time that the doorbell resides strictly in
/// [`XeBufferPlacement::Vram`], structurally preventing `MI_SEMAPHORE_WAIT` from ever
/// polling Host SYSMEM over PCIe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramDoorbellAddr(u64);

impl VramDoorbellAddr {
    /// Validate a candidate doorbell GPU VA and its backing [`XeBufferPlacement`].
    pub fn from_placement(gpu_va: u64, placement: XeBufferPlacement) -> L0Result<Self> {
        if placement != XeBufferPlacement::Vram {
            return Err(L0Error::InvalidArgument(
                "persistent ring doorbell must reside in VRAM (Host SYSMEM polling is prohibited)"
                    .into(),
            ));
        }
        if gpu_va == 0 || !gpu_va.is_multiple_of(8) {
            return Err(L0Error::InvalidArgument(format!(
                "persistent ring doorbell GPU VA 0x{gpu_va:x} must be non-zero and 8-byte aligned"
            )));
        }
        Ok(Self(gpu_va))
    }

    /// Validate that `bo` is CPU-visible VRAM and return its offset-0 doorbell GPU VA.
    pub fn from_buffer(bo: &XeBuffer) -> L0Result<Self> {
        if bo.cpu_ptr().is_none() {
            return Err(L0Error::InvalidArgument(
                "persistent ring doorbell VRAM buffer must be CPU-visible WC mapped".into(),
            ));
        }
        Self::from_placement(bo.gpu_va() + DOORBELL_OFFSET as u64, bo.placement())
    }

    /// Return the validated VRAM GPU virtual address.
    #[inline]
    #[must_use]
    pub const fn gpu_va(self) -> u64 {
        self.0
    }

    /// Return the cacheline-isolated VRAM scratch qword VA (`gpu_va + 64`) used as the
    /// `PIPE_CONTROL` post-sync write target during slot-transition invalidation.
    #[inline]
    #[must_use]
    pub const fn scratch_gpu_va(self) -> u64 {
        self.0 + DOORBELL_SCRATCH_DELTA
    }
}

/// Encode a CCS pipeline preamble with uncached `GeneralState`/`IndirectObject` MOCS so
/// CPU-written WC IOH payloads remain coherent across persistent ring wraps.
pub fn encode_ring_ccs_preamble(
    gen: XeGen,
    instruction_base_va: u64,
    ring_ioh_base_va: u64,
    has_dpas: bool,
    large_grf: bool,
    disable_eu_fusion: bool,
    out: &mut Vec<u32>,
) {
    encode_ccs_batch_preamble(
        gen,
        instruction_base_va,
        ring_ioh_base_va,
        CcsMode {
            has_dpas,
            large_grf,
            disable_eu_fusion,
        },
        CcsCachePolicy::InvalidateAll,
        false,
        out,
    );
}

/// Encode the persistent ring slot tail:
/// 1. Completion `PIPE_CONTROL` (`POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA`, `flush_llc = false`)
///    writing 64-bit `seq` into the Host SYSMEM completion mailbox; sets `hdc + untyped_dp +
///    dc_flush` when `flush_dc = true` (slots with un-ordered `st.uc` D2H stores) and stays
///    lightweight (`cs_stall + pipe_control_flush`) on pure compute or pre-flushed `ev_route` slots.
/// 2. `MI_SEMAPHORE_WAIT` (`POLLING_MODE`, `>=`, PPGTT) strictly on `doorbell_vram` waiting
///    for `next_doorbell`.
/// 3. `4 KiB` (`1024` DWords, one PPGTT page) of `MI_NOOP` prefetch fence so DG2's CS command
///    prefetcher cannot speculatively follow `MI_BATCH_BUFFER_START` into a recycled slot before
///    doorbell wake.
/// 4. Post-wake `PIPE_CONTROL`: lightweight `cs_stall + command_cache_invalidate` on 63/64
///    non-wrap submits (keeping L3-RO, Constant, Texture, State, and VF caches hot and avoiding
///    a per-submit VRAM post-sync round-trip); on ring wraparound (`flush_l3_on_wrap = true`,
///    once per `RING_SLOTS` submits) emits the full HDC/DC/L3 flush + cache invalidation +
///    VRAM scratch post-sync so recycled slots never hit stale lines from the prior lap.
/// 5. First-level chained `MI_BATCH_BUFFER_START` (`ASI_PPGTT`, `FIRST_LEVEL_BATCH`) jumping
///    to `next_slot_cmd_va`.
#[expect(
    clippy::too_many_arguments,
    reason = "Hardware packet encoder grouping generation, mailbox, doorbell, jump target, and flush flags"
)]
pub fn encode_ring_slot_tail(
    gen: XeGen,
    completed_mailbox_host_va: u64,
    seq: u64,
    doorbell_vram: VramDoorbellAddr,
    next_doorbell: u32,
    next_slot_cmd_va: u64,
    flush_dc: bool,
    flush_l3_on_wrap: bool,
    out: &mut Vec<u32>,
) {
    encode_ring_slot_tail_with_noop(
        gen,
        completed_mailbox_host_va,
        seq,
        doorbell_vram,
        next_doorbell,
        next_slot_cmd_va,
        flush_dc,
        flush_l3_on_wrap,
        RING_PREFETCH_NOOP_DWORDS,
        out,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Hardware packet encoder grouping generation, mailbox, doorbell, jump target, flush flags, and NOOP fence"
)]
fn encode_ring_slot_tail_with_noop(
    gen: XeGen,
    completed_mailbox_host_va: u64,
    seq: u64,
    doorbell_vram: VramDoorbellAddr,
    next_doorbell: u32,
    next_slot_cmd_va: u64,
    flush_dc: bool,
    flush_l3_on_wrap: bool,
    noop_dwords: usize,
    out: &mut Vec<u32>,
) {
    PipeControl {
        hdc_pipeline_flush_enable: flush_dc,
        untyped_data_port_cache_flush_enable: flush_dc,
        dc_flush_enable: flush_dc,
        pipe_control_flush_enable: true,
        command_streamer_stall_enable: true,
        post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
        destination_address_type: PipeControl::DAT_PPGTT,
        address: completed_mailbox_host_va,
        immediate_data: seq,
        ..Default::default()
    }
    .emit(out);
    encode_vram_semaphore_wait_va(gen, doorbell_vram.gpu_va(), next_doorbell, out);
    out.resize(out.len() + noop_dwords, 0);
    if flush_l3_on_wrap {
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
            post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
            destination_address_type: PipeControl::DAT_PPGTT,
            address: doorbell_vram.scratch_gpu_va(),
            immediate_data: seq,
            ..Default::default()
        }
        .emit(out);
    } else {
        PipeControl {
            command_streamer_stall_enable: true,
            command_cache_invalidate_enable: true,
            ..Default::default()
        }
        .emit(out);
    }
    MiBatchBufferStart {
        address_space_indicator: MiBatchBufferStart::ASI_PPGTT,
        second_level_batch_buffer: MiBatchBufferStart::SECOND_LEVEL_BATCH_BUFFER_FIRST_LEVEL_BATCH,
        batch_buffer_start_address: next_slot_cmd_va,
        ..Default::default()
    }
    .emit(out);
}

/// Encode a bounded-park slot (`PIPE_CONTROL` full L3/DC flush + `MI_BATCH_BUFFER_END` +
/// `MI_NOOP` padding to 64 bytes) so the armed LR batch flushes all dirty CCS L3 cachelines
/// to GDDR6 and cleanly exits, triggering its KMD user fence.
pub fn encode_ring_park_slot(out: &mut Vec<u32>) {
    let start = out.len();
    encode_ccs_full_flush(out);
    MiBatchBufferEnd::default().emit(out);
    out.resize(start + RING_PARK_DWORDS, 0);
}

#[derive(Debug, Clone, Copy)]
struct ArmedState {
    next_slot: usize,
    doorbell: u32,
    arm_epoch: u64,
}

struct RingInner {
    device: XeDevice,
    queue_id: u32,
    gen: XeGen,
    ring_bo: XeBuffer,
    doorbell_bo: XeBuffer,
    doorbell_va: VramDoorbellAddr,
    mailbox_bo: XeBuffer,
    armed: Option<ArmedState>,
    closed: bool,
    batch_open: bool,
    next_slot: usize,
    last_submitted_seq: u64,
    arm_epoch_counter: u64,
    arm_count: u64,
    park_count: u64,
    slot_seq: [u64; RING_SLOTS],
    idle_timeout: Option<Duration>,
    epoch_start: Instant,
    last_activity_ns: Arc<AtomicU64>,
}

impl RingInner {
    fn completed_seq(&self) -> u64 {
        read_mailbox_word(&self.mailbox_bo, MAILBOX_COMPLETED_OFFSET)
    }

    fn kmd_fence_val(&self) -> u64 {
        read_mailbox_word(&self.mailbox_bo, MAILBOX_KMD_FENCE_OFFSET)
    }

    fn completed_mailbox_va(&self) -> u64 {
        self.mailbox_bo.gpu_va() + MAILBOX_COMPLETED_OFFSET as u64
    }

    fn kmd_fence_va(&self) -> u64 {
        self.mailbox_bo.gpu_va() + MAILBOX_KMD_FENCE_OFFSET as u64
    }

    fn slot_cmd_va(&self, slot: usize) -> u64 {
        self.ring_bo.gpu_va() + ring_slot_cmd_offset(slot) as u64
    }

    fn touch_activity(&self) {
        let ns = self
            .epoch_start
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        self.last_activity_ns.store(ns, Ordering::Relaxed);
    }

    fn idle_elapsed(&self) -> Duration {
        let now_ns = self
            .epoch_start
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        let last_ns = self.last_activity_ns.load(Ordering::Relaxed);
        Duration::from_nanos(now_ns.saturating_sub(last_ns))
    }

    fn write_doorbell(&mut self, val: u32) -> L0Result<()> {
        let ptr = self
            .doorbell_bo
            .cpu_ptr()
            .ok_or_else(|| L0Error::InvalidArgument("doorbell VRAM BO is not CPU-mapped".into()))?;
        // SAFETY: `doorbell_bo` is a live 64 KiB WC-mapped VRAM BO owned by `self`; offset 0
        // is 64 KiB-aligned and exclusively written under `&mut self`.
        unsafe {
            ptr.add(DOORBELL_OFFSET)
                .cast::<u64>()
                .write_volatile(u64::from(val));
        }
        Ok(())
    }

    fn wait_completed_locked(&self, target_seq: u64) -> L0Result<()> {
        wait_atomic_seq(
            &self.device,
            self.queue_id,
            || self.completed_seq(),
            target_seq,
        )
    }

    fn wait_kmd_fence(&self, target_epoch: u64) -> L0Result<()> {
        let start = Instant::now();
        loop {
            if self.kmd_fence_val() >= target_epoch {
                return Ok(());
            }
            if start.elapsed() >= RING_SPIN_BUDGET {
                break;
            }
            std::hint::spin_loop();
        }
        let ptr = self
            .mailbox_bo
            .cpu_ptr()
            .ok_or_else(|| L0Error::InvalidArgument("mailbox BO is not CPU-mapped".into()))?;
        let kmd_cpu_addr = (ptr as u64) + MAILBOX_KMD_FENCE_OFFSET as u64;
        // SAFETY: `self.mailbox_bo` stays mapped for the whole call and offset 8 is 8-byte aligned.
        unsafe {
            self.device.wait_user_fence_addr(
                kmd_cpu_addr,
                target_epoch,
                DRM_XE_UFENCE_WAIT_OP_GTE,
                u64::MAX,
                XE_HOST_WAIT_TIMEOUT_NS,
                self.queue_id,
            )
        }
    }

    fn park_locked(&mut self) -> L0Result<()> {
        self.batch_open = false;
        let Some(state) = self.armed else {
            return Ok(());
        };
        let slot = state.next_slot;
        let prev_seq = self.slot_seq[slot];
        if prev_seq > 0 {
            self.wait_completed_locked(prev_seq)?;
        }
        let mut park_cmd = Vec::with_capacity(RING_PARK_DWORDS);
        encode_ring_park_slot(&mut park_cmd);
        self.ring_bo
            .write_dwords(ring_slot_cmd_offset(slot), &park_cmd)?;
        cpu_wc_store_fence();
        self.write_doorbell(state.doorbell.wrapping_add(1))?;
        cpu_wc_store_fence();

        // Clear armed state before returning even if `wait_kmd_fence` errors so Drop never re-hangs.
        self.armed = None;
        self.next_slot = 0;
        self.slot_seq.fill(0);
        let wait_res = self.wait_kmd_fence(state.arm_epoch);
        let _ = self.write_doorbell(0);
        cpu_wc_store_fence();
        wait_res?;
        self.park_count += 1;
        super::backend::record_stat(|s| &s.ring_parks);
        Ok(())
    }

    fn submit_slot_locked(
        &mut self,
        slot: usize,
        ioh: &[u8],
        h2d_stage: &[u8],
        cmd: &mut Vec<u32>,
        flush_dc: bool,
    ) -> L0Result<(u64, bool)> {
        self.batch_open = false;
        if slot >= RING_SLOTS {
            return Err(L0Error::InvalidArgument(format!(
                "ring slot {slot} >= {RING_SLOTS}"
            )));
        }
        if ioh.len() > RING_SLOT_IOH_BYTES {
            return Err(L0Error::InvalidArgument(format!(
                "ring slot IOH {} B exceeds {RING_SLOT_IOH_BYTES} B",
                ioh.len()
            )));
        }
        if h2d_stage.len() > RING_SLOT_STAGE_BYTES {
            return Err(L0Error::InvalidArgument(format!(
                "ring slot H2D stage {} B exceeds {RING_SLOT_STAGE_BYTES} B",
                h2d_stage.len()
            )));
        }
        if cmd.len() + RING_TAIL_DWORDS > RING_SLOT_CMD_DWORDS {
            return Err(L0Error::InvalidArgument(format!(
                "ring slot CMD {} DW + tail exceeds {RING_SLOT_CMD_DWORDS} DW",
                cmd.len()
            )));
        }

        // Prevent 32-bit `MI_SEMAPHORE_WAIT` doorbell wrap by parking cleanly before saturation.
        if self
            .armed
            .is_some_and(|s| s.doorbell >= DOORBELL_WRAP_PARK_THRESHOLD)
        {
            self.park_locked()?;
        }

        let prev_seq = self.slot_seq[slot];
        if prev_seq > 0 && self.completed_seq() < prev_seq {
            self.wait_completed_locked(prev_seq)?;
        }

        let seq = self.last_submitted_seq + 1;
        let next_slot = ring_next_slot(slot);
        let (was_armed, wake_doorbell, next_doorbell) = match self.armed {
            Some(state) => {
                debug_assert_eq!(state.next_slot, slot);
                let wake = state.doorbell + 1;
                (true, wake, wake + 1)
            }
            None => (false, 1u32, 2u32),
        };

        let flush_l3_on_wrap = next_slot == 0;
        encode_ring_slot_tail_with_noop(
            self.gen,
            self.completed_mailbox_va(),
            seq,
            self.doorbell_va,
            next_doorbell,
            self.slot_cmd_va(next_slot),
            flush_dc,
            flush_l3_on_wrap,
            super::backend::ab_noop_dwords(),
            cmd,
        );
        super::backend::record_ring_submit(flush_l3_on_wrap, flush_dc);

        if ioh.len() > RING_IOH_RESERVED {
            self.ring_bo.write_bytes(
                ring_slot_ioh_offset(slot) + RING_IOH_RESERVED,
                &ioh[RING_IOH_RESERVED..],
            )?;
        }
        if !h2d_stage.is_empty() {
            self.ring_bo
                .write_bytes(ring_slot_stage_offset(slot), h2d_stage)?;
        }
        self.ring_bo.write_dwords(ring_slot_cmd_offset(slot), cmd)?;
        cpu_wc_store_fence();

        let newly_armed = if was_armed {
            self.write_doorbell(wake_doorbell)?;
            cpu_wc_store_fence();
            if let Some(state) = self.armed.as_mut() {
                state.next_slot = next_slot;
                state.doorbell = wake_doorbell;
            }
            false
        } else {
            self.write_doorbell(wake_doorbell)?;
            cpu_wc_store_fence();
            self.arm_epoch_counter += 1;
            let epoch = self.arm_epoch_counter;
            let sync = DrmXeSync::signal_user_fence(self.kmd_fence_va(), epoch);
            self.device
                .exec(self.queue_id, self.slot_cmd_va(slot), &[sync])?;
            self.armed = Some(ArmedState {
                next_slot,
                doorbell: wake_doorbell,
                arm_epoch: epoch,
            });
            self.arm_count += 1;
            super::backend::record_stat(|s| &s.ring_rearms);
            true
        };

        self.slot_seq[slot] = seq;
        self.next_slot = next_slot;
        self.last_submitted_seq = seq;
        self.touch_activity();
        Ok((seq, newly_armed))
    }
}

fn read_mailbox_word(mailbox_bo: &XeBuffer, offset: usize) -> u64 {
    mailbox_bo.cpu_ptr().map_or(0, |ptr| {
        // SAFETY: `mailbox_bo` is a live 4 KiB-aligned mapped host BO; `offset` is 8-byte aligned
        // (`0` or `8`), holding an atomic GPU/KMD-written qword.
        unsafe { &*ptr.add(offset).cast::<AtomicU64>() }.load(Ordering::Acquire)
    })
}

fn wait_atomic_seq(
    device: &XeDevice,
    queue_id: u32,
    read_seq: impl Fn() -> u64,
    target_seq: u64,
) -> L0Result<()> {
    if target_seq == 0 || read_seq() >= target_seq {
        return Ok(());
    }
    let start = Instant::now();
    loop {
        if read_seq() >= target_seq {
            return Ok(());
        }
        if start.elapsed() >= RING_SPIN_BUDGET {
            break;
        }
        std::hint::spin_loop();
    }

    let mut sleep_us = 50u64;
    let mut last_ban_check = Instant::now();
    loop {
        if read_seq() >= target_seq {
            return Ok(());
        }
        let elapsed = start.elapsed();
        if elapsed >= RING_WAIT_TIMEOUT {
            return Err(L0Error::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "persistent CCS ring timed out after {} ms waiting for seq {target_seq} \
                     (observed {}, queue={queue_id})",
                    elapsed.as_millis(),
                    read_seq()
                ),
            )));
        }
        if last_ban_check.elapsed() >= RING_BAN_CHECK_INTERVAL {
            last_ban_check = Instant::now();
            if device.is_queue_banned(queue_id).unwrap_or(false) {
                return Err(L0Error::Io(io::Error::other(format!(
                    "persistent CCS exec_queue {queue_id} banned by xe.ko while waiting for seq {target_seq}"
                ))));
            }
        }
        std::thread::sleep(Duration::from_micros(sleep_us));
        sleep_us = (sleep_us * 2).min(250);
    }
}

struct IdleReaper {
    rings: Mutex<Vec<Weak<Mutex<RingInner>>>>,
    wake: Condvar,
}

impl IdleReaper {
    fn global() -> &'static Self {
        static REAPER: OnceLock<IdleReaper> = OnceLock::new();
        REAPER.get_or_init(|| {
            let reaper = Self {
                rings: Mutex::new(Vec::new()),
                wake: Condvar::new(),
            };
            let _ = std::thread::Builder::new()
                .name("xedeek-xe-ring-park".into())
                .spawn(reaper_loop);
            reaper
        })
    }

    fn register(&self, ring: &Arc<Mutex<RingInner>>) {
        let mut guard = self.rings.lock().unwrap_or_else(PoisonError::into_inner);
        guard.retain(|w| w.strong_count() > 0);
        if !guard.iter().any(|w| Weak::ptr_eq(w, &Arc::downgrade(ring))) {
            guard.push(Arc::downgrade(ring));
        }
        self.wake.notify_one();
    }

    fn notify(&self) {
        self.wake.notify_one();
    }
}

fn reaper_loop() {
    let reaper = IdleReaper::global();
    let mut guard = reaper.rings.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        guard.retain(|w| w.strong_count() > 0);
        if guard.is_empty() {
            guard = reaper
                .wake
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
            continue;
        }
        let candidates: Vec<Arc<Mutex<RingInner>>> =
            guard.iter().filter_map(Weak::upgrade).collect();
        drop(guard);

        let mut min_wait: Option<Duration> = None;
        for ring in candidates {
            let Ok(mut inner) = ring.try_lock() else {
                // Active submit/sync in progress; re-check soon without blocking hot path.
                min_wait = Some(min_wait.map_or(Duration::from_millis(20), |w| {
                    w.min(Duration::from_millis(20))
                }));
                continue;
            };
            if inner.closed || inner.armed.is_none() {
                continue;
            }
            let Some(timeout) = inner.idle_timeout else {
                continue;
            };
            let gpu_idle = inner.completed_seq() >= inner.last_submitted_seq;
            if inner.batch_open || !gpu_idle {
                min_wait = Some(min_wait.map_or(timeout, |w| w.min(timeout)));
                continue;
            }
            let elapsed = inner.idle_elapsed();
            if elapsed >= timeout {
                let _ = inner.park_locked();
            } else {
                let rem = timeout.saturating_sub(elapsed);
                min_wait = Some(min_wait.map_or(rem, |w| w.min(rem)));
            }
        }

        guard = reaper.rings.lock().unwrap_or_else(PoisonError::into_inner);
        match min_wait {
            Some(wait) => {
                let (g, _) = reaper
                    .wake
                    .wait_timeout(guard, wait)
                    .unwrap_or_else(PoisonError::into_inner);
                guard = g;
            }
            None => {
                guard = reaper
                    .wake
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }
}

/// Bounded-safe persistent direct-submission ring for one CCS exec queue.
pub struct XePersistentRing {
    device: XeDevice,
    queue_id: u32,
    ring_bo_gpu_va: u64,
    doorbell_va: VramDoorbellAddr,
    mailbox_completed_ptr: usize,
    last_activity_ns: Arc<AtomicU64>,
    epoch_start: Instant,
    _vm_bind_guard: Arc<PreVmBindHook>,
    inner: Arc<Mutex<RingInner>>,
}

impl XePersistentRing {
    /// Allocate an `8 MiB` WC VRAM ring BO (`PAT = UC`), a `64 KiB` WC VRAM doorbell BO
    /// (`PAT = UC`), and a `4 KiB` coherent WB Host SYSMEM completion/KMD mailbox BO.
    pub fn new(device: &XeDevice, queue_id: u32) -> L0Result<Self> {
        Self::with_idle_timeout(device, queue_id, configured_idle_park_timeout())
    }

    /// Create a persistent ring with an explicit idle auto-park timeout (`None` disables timer).
    pub fn with_idle_timeout(
        device: &XeDevice,
        queue_id: u32,
        idle_timeout: Option<Duration>,
    ) -> L0Result<Self> {
        if queue_id == 0 {
            return Err(L0Error::InvalidArgument(
                "XePersistentRing requires a non-zero CCS exec_queue_id".into(),
            ));
        }
        let gen = device.info().gen;
        let pat_wb = device.info().pat().wb;
        let pat_uc = device.info().pat().uc;
        let ring_bo = XeBuffer::alloc_vram_with_options(
            device,
            RING_BO_BYTES,
            pat_wb,
            VRAM_ALIGN_2MIB,
            true,
            true,
        )?;
        if ring_bo.placement() != XeBufferPlacement::Vram || ring_bo.cpu_ptr().is_none() {
            return Err(L0Error::InvalidArgument(
                "persistent ring BO must be CPU-visible WC VRAM".into(),
            ));
        }

        let mut doorbell_bo = XeBuffer::alloc_vram_with_options(
            device,
            DOORBELL_BO_REQUESTED_BYTES,
            pat_uc,
            VRAM_MIN_PAGE_64K,
            false,
            true,
        )?;
        let doorbell_va = VramDoorbellAddr::from_buffer(&doorbell_bo)?;
        doorbell_bo.write_bytes(0, &[0u8; DOORBELL_BO_REQUESTED_BYTES])?;
        cpu_wc_store_fence();

        let mut mailbox_bo = XeBuffer::alloc_host(device, 4096)?;
        if let Some(slice) = mailbox_bo.as_mut_slice() {
            slice[..64].fill(0);
        }
        let mailbox_completed_ptr = mailbox_bo
            .cpu_ptr()
            .ok_or_else(|| L0Error::InvalidArgument("mailbox BO is not CPU-mapped".into()))?
            as usize
            + MAILBOX_COMPLETED_OFFSET;

        let ring_bo_gpu_va = ring_bo.gpu_va();
        let epoch_start = Instant::now();
        let last_activity_ns = Arc::new(AtomicU64::new(0));
        let inner = Arc::new(Mutex::new(RingInner {
            device: device.clone(),
            queue_id,
            gen,
            ring_bo,
            doorbell_bo,
            doorbell_va,
            mailbox_bo,
            armed: None,
            closed: false,
            batch_open: false,
            next_slot: 0,
            last_submitted_seq: 0,
            arm_epoch_counter: 0,
            arm_count: 0,
            park_count: 0,
            slot_seq: [0; RING_SLOTS],
            idle_timeout,
            epoch_start,
            last_activity_ns: Arc::clone(&last_activity_ns),
        }));
        if idle_timeout.is_some() {
            IdleReaper::global().register(&inner);
        }
        let hook_inner = Arc::downgrade(&inner);
        let vm_bind_guard: Arc<PreVmBindHook> = Arc::new(move || {
            if let Some(ring_inner) = hook_inner.upgrade() {
                let mut guard = ring_inner.lock().unwrap_or_else(PoisonError::into_inner);
                if guard.armed.is_some() && !guard.batch_open {
                    let _ = guard.park_locked();
                }
            }
        });
        device.register_pre_vm_bind_hook(Arc::downgrade(&vm_bind_guard));
        Ok(Self {
            device: device.clone(),
            queue_id,
            ring_bo_gpu_va,
            doorbell_va,
            mailbox_completed_ptr,
            last_activity_ns,
            epoch_start,
            _vm_bind_guard: vm_bind_guard,
            inner,
        })
    }

    /// Base GPU VA of the contiguous `8 MiB` ring BO (`GeneralStateBaseAddress` for all slots).
    #[inline]
    #[must_use]
    pub const fn ring_ioh_base_va(&self) -> u64 {
        self.ring_bo_gpu_va
    }

    /// Validated VRAM GPU VA of the Doorbell QWord.
    #[inline]
    #[must_use]
    pub const fn doorbell_vram_addr(&self) -> VramDoorbellAddr {
        self.doorbell_va
    }

    /// Latest GPU completion sequence observed in the coherent Host SYSMEM mailbox.
    #[inline]
    #[must_use]
    pub fn completed_seq(&self) -> u64 {
        // SAFETY: `self.mailbox_completed_ptr` points to offset 0 of `mailbox_bo`, which is
        // owned by `self.inner` (`Arc`) for the full lifetime of `&self` and is 4 KiB-aligned.
        unsafe { &*(self.mailbox_completed_ptr as *const AtomicU64) }.load(Ordering::Acquire)
    }

    /// Reserve the next ring slot for building a batch, preventing idle auto-park until submitted.
    pub fn begin_slot(&self) -> L0Result<usize> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.batch_open = true;
        inner.touch_activity();
        let slot = inner.next_slot;
        let prev_seq = inner.slot_seq[slot];
        if prev_seq > 0 && inner.completed_seq() < prev_seq {
            inner.wait_completed_locked(prev_seq)?;
        }
        Ok(slot)
    }

    /// Submit `ioh` and `cmd` into `slot`, arming via one `DRM_IOCTL_XE_EXEC` if parked or
    /// waking via VRAM Doorbell write (zero ioctls!) if already armed. Returns the batch sequence.
    pub fn submit_slot(&self, slot: usize, ioh: &[u8], cmd: &mut Vec<u32>) -> L0Result<u64> {
        self.submit_slot_with_options(slot, ioh, &[], cmd, true)
    }

    /// Submit `ioh`, optional WC VRAM `h2d_stage` bytes, and `cmd` into `slot`, gating the
    /// completion `PIPE_CONTROL` HDC/DC flush on `flush_dc`.
    pub(crate) fn submit_slot_with_options(
        &self,
        slot: usize,
        ioh: &[u8],
        h2d_stage: &[u8],
        cmd: &mut Vec<u32>,
        flush_dc: bool,
    ) -> L0Result<u64> {
        let (seq, newly_armed, has_idle_timer) = {
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let (seq, newly_armed) =
                inner.submit_slot_locked(slot, ioh, h2d_stage, cmd, flush_dc)?;
            (seq, newly_armed, inner.idle_timeout.is_some())
        };
        if newly_armed && has_idle_timer {
            IdleReaper::global().notify();
        }
        Ok(seq)
    }

    /// Wait until `target_seq` is observed in the coherent Host SYSMEM completion mailbox
    /// (zero ioctls on the hot path; keeps the ring armed).
    pub fn wait_seq(&self, target_seq: u64) -> L0Result<()> {
        wait_atomic_seq(
            &self.device,
            self.queue_id,
            || self.completed_seq(),
            target_seq,
        )?;
        self.touch_activity_lockfree();
        Ok(())
    }

    /// Wait until every batch submitted to this ring has completed (keeps ring armed).
    pub fn wait_idle(&self) -> L0Result<()> {
        let target = self
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_submitted_seq;
        self.wait_seq(target)
    }

    /// Cleanly park the ring via `MI_BATCH_BUFFER_END` + KMD user fence wait.
    pub fn park(&self) -> L0Result<()> {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .park_locked()
    }

    /// Park (and flush L3 to GDDR6) only if the ring is currently idle and no batch is open.
    /// Returns `Ok(true)` if the ring is now parked, or `Ok(false)` if work is still in flight.
    pub(crate) fn park_if_idle(&self) -> L0Result<bool> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.armed.is_none() {
            return Ok(true);
        }
        if inner.batch_open || inner.completed_seq() < inner.last_submitted_seq {
            return Ok(false);
        }
        inner.park_locked()?;
        Ok(true)
    }

    /// Permanently close and park the ring (called before destroying `queue_id`).
    pub(crate) fn close_and_park(&self) -> L0Result<()> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.closed = true;
        inner.park_locked()
    }

    /// Returns `true` while the persistent LR batch is actively armed on CCS.
    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .armed
            .is_some()
    }

    /// Total number of `DRM_IOCTL_XE_EXEC` arm calls issued over this ring's lifetime.
    #[must_use]
    pub fn arm_count(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .arm_count
    }

    /// Total number of completed bounded parks over this ring's lifetime.
    #[must_use]
    pub fn park_count(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .park_count
    }

    #[inline]
    fn touch_activity_lockfree(&self) {
        let ns = self
            .epoch_start
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        self.last_activity_ns.store(ns, Ordering::Relaxed);
    }
}

impl Drop for XePersistentRing {
    fn drop(&mut self) {
        let _ = self.close_and_park();
    }
}
