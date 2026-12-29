//! Pre-baked WC-mapped CCS command batches with in-place `u32` patching.
//!
//! Eliminates per-step host command encoding by recording an entire layer sequence once
//! into a CPU-visible WC-mapped VRAM buffer (`XeBuffer::alloc_vram_mappable`), then
//! patching dynamic scalar fields in-place via direct WC writes (`~0.36 us` for 48 dynamic
//! decode launches on Arc A770) and submitting a single `DRM_IOCTL_XE_EXEC`.
//!
//! Note: GPU-side `MI_COPY_MEM_MEM` multi-step self-drive was evaluated on Arc A770 and
//! dropped (`560.8 us/step`, `+79 us/step` slower than CPU direct-write WC patching at
//! `482.0 us/step`).

use std::ops::Range;

use crate::error::{L0Error, L0Result};

use super::device::{align_up, XeDevice, XeGen, DEFAULT_WAIT_TIMEOUT_NS, VRAM_ALIGN_2MIB};
use super::dispatch::{
    encode_ccs_batch_preamble, encode_ccs_mode_switch, encode_ccs_preamble,
    encode_compute_walker_with_sync, encode_fence_and_end, is_fused_eu_disabled_for_dpas,
    pack_kernel_payload, walker_inline_data_byte_offset, CcsCachePolicy, CcsMode, XeFencePage,
    XeKernelArg,
};
use super::heap::{InstructionHeap, LoadedKernel};
use super::mem::XeBuffer;
use super::packets_gen::{MiBatchBufferEnd, MiCopyMemMem, MiStoreDataImm, PipeControl};
use super::sync::encode_ccs_full_flush;

/// 64-byte alignment for IOH payloads and command buffer entry points.
const BATCH_ALIGN: usize = 64;
/// Upper bound on one recorded launch: `COMPUTE_WALKER` (`<= 40` DW) + `PIPE_CONTROL` (`6` DW).
const LAUNCH_MAX_DWORDS: usize = 46;

/// Exact byte offset (within the owning pre-baked BO) and bound GPU VA of a patchable
/// 4-byte (`u32`/`i32`) scalar inside a recorded kernel's argument payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XePatchSlot {
    /// Byte offset inside the owning [`XePrebakedBatch`] BO (4-byte aligned).
    pub byte_offset: usize,
    /// Bound 48-bit GPU virtual address corresponding to `byte_offset`.
    pub gpu_va: u64,
}

/// Relative location of a patchable 4-byte scalar before the final BO GPU VA is assigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelativePatchField {
    /// Whether the field lives inside `COMPUTE_WALKER.inline_data` (command stream) vs IOH.
    pub in_cmd_stream: bool,
    /// Byte offset from the start of either the IOH region or the command stream region.
    pub region_byte_offset: usize,
}

/// Resolve the exact byte offset of a `4`-byte field at `field_offset_in_arg` inside
/// explicit by-value argument `arg_index` of `kernel` (either inside `ioh_offset` or inside the
/// walker's inline data at `inline_data_byte_offset`).
pub(crate) fn locate_byvalue_u32_field(
    kernel: &LoadedKernel,
    arg_index: u32,
    field_offset_in_arg: usize,
    ioh_offset: usize,
    inline_data_byte_offset: usize,
) -> L0Result<RelativePatchField> {
    let field_end = field_offset_in_arg + 4;
    let slice_meta = kernel
        .ze_info
        .explicit_args()
        .into_iter()
        .find(|s| {
            s.arg_index == Some(arg_index)
                && s.arg_type == "arg_byvalue"
                && (s.source_offset as usize) <= field_offset_in_arg
                && ((s.source_offset + s.size) as usize) >= field_end
        })
        .ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "kernel `{}` arg {arg_index} has no arg_byvalue slice covering \
                 bytes {field_offset_in_arg}..{field_end}",
                kernel.name
            ))
        })?;
    let ct_offset =
        (slice_meta.offset as usize) + (field_offset_in_arg - (slice_meta.source_offset as usize));
    locate_cross_thread(kernel, ct_offset, 4, ioh_offset, inline_data_byte_offset)
}

/// Resolve every payload slice of explicit argument `arg_index` (pointer or by-value) to its
/// patch location, paired with the byte range of the argument value it holds.
pub(crate) fn locate_arg_slices(
    kernel: &LoadedKernel,
    arg_index: u32,
    ioh_offset: usize,
    inline_data_byte_offset: usize,
) -> L0Result<Vec<(RelativePatchField, Range<usize>)>> {
    let slices: Vec<_> = kernel
        .ze_info
        .explicit_args()
        .into_iter()
        .filter(|s| s.arg_index == Some(arg_index))
        .map(|s| {
            let rel = locate_cross_thread(
                kernel,
                s.offset as usize,
                s.size as usize,
                ioh_offset,
                inline_data_byte_offset,
            )?;
            let src = s.source_offset as usize;
            Ok((rel, src..src + s.size as usize))
        })
        .collect::<L0Result<_>>()?;
    if slices.is_empty() {
        return Err(L0Error::InvalidArgument(format!(
            "kernel `{}` has no payload slice for arg {arg_index}",
            kernel.name
        )));
    }
    Ok(slices)
}

/// Map `len` cross-thread payload bytes at `ct_offset` into `COMPUTE_WALKER.inline_data`
/// (command stream) or the IOH region.
fn locate_cross_thread(
    kernel: &LoadedKernel,
    ct_offset: usize,
    len: usize,
    ioh_offset: usize,
    inline_data_byte_offset: usize,
) -> L0Result<RelativePatchField> {
    let inline_req = kernel.ze_info.execution_env.inline_data_payload_size as usize;
    let inline_take = inline_req.min(32).min(kernel.cross_thread_size as usize);

    if inline_take > 0 && ct_offset < inline_take {
        if ct_offset + len > inline_take {
            return Err(L0Error::InvalidArgument(format!(
                "kernel `{}` payload bytes at ct_offset {ct_offset} straddle \
                 inline_data boundary ({inline_take})",
                kernel.name
            )));
        }
        return Ok(RelativePatchField {
            in_cmd_stream: true,
            region_byte_offset: inline_data_byte_offset + ct_offset,
        });
    }

    Ok(RelativePatchField {
        in_cmd_stream: false,
        region_byte_offset: ioh_offset + (ct_offset - inline_take),
    })
}

fn encode_imm_stores_ccs(
    dst_gpu_va: u64,
    byte_len: usize,
    mut dword_at: impl FnMut(usize) -> u32,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    if byte_len == 0 || !byte_len.is_multiple_of(4) || !dst_gpu_va.is_multiple_of(4) {
        return Err(L0Error::InvalidArgument(format!(
            "inline CCS store requires non-zero 4-byte aligned va=0x{dst_gpu_va:x}, len={byte_len}"
        )));
    }
    let mut off = 0usize;
    while off < byte_len {
        let addr = dst_gpu_va + off as u64;
        let can_qword = addr.is_multiple_of(8) && (byte_len - off) >= 8;
        let step = if can_qword { 8 } else { 4 };
        let is_last = off + step == byte_len;
        if can_qword {
            let lo = u64::from(dword_at(off));
            let hi = u64::from(dword_at(off + 4));
            MiStoreDataImm {
                dword_length: 3,
                force_write_completion_check: is_last,
                store_qword: 1,
                address: addr,
                immediate_data: lo | (hi << 32),
                ..Default::default()
            }
            .emit(out);
        } else {
            MiStoreDataImm {
                dword_length: 2,
                force_write_completion_check: is_last,
                store_qword: 0,
                address: addr,
                immediate_data: u64::from(dword_at(off)),
                ..Default::default()
            }
            .emit(out);
        }
        off += step;
    }
    PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: true,
        command_streamer_stall_enable: true,
        state_cache_invalidation_enable: true,
        constant_cache_invalidation_enable: true,
        texture_cache_invalidation_enable: true,
        l3_read_only_cache_invalidation_enable: true,
        ..Default::default()
    }
    .emit(out);
    Ok(())
}

/// Encode inline GPU zero-fill of `[dst_gpu_va, dst_gpu_va + byte_len)` using QWord/DWord
/// `MI_STORE_DATA_IMM` packets followed by a `PIPE_CONTROL` flush + CS stall.
pub(crate) fn encode_zero_fill_ccs(
    dst_gpu_va: u64,
    byte_len: usize,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    encode_imm_stores_ccs(dst_gpu_va, byte_len, |_| 0, out)
}

/// Encode inline GPU H2D write of `data` into `[dst_gpu_va, dst_gpu_va + data.len())` on CCS
/// using QWord/DWord `MI_STORE_DATA_IMM` packets followed by a `PIPE_CONTROL` flush + CS stall.
pub(crate) fn encode_inline_write_ccs(
    dst_gpu_va: u64,
    data: &[u8],
    out: &mut Vec<u32>,
) -> L0Result<()> {
    encode_imm_stores_ccs(
        dst_gpu_va,
        data.len(),
        |off| u32::from_le_bytes(data[off..off + 4].try_into().unwrap_or([0; 4])),
        out,
    )
}

/// Encode an inline CCS `MI_COPY_MEM_MEM` copy of `[src_gpu_va, src_gpu_va + byte_len)` to
/// `[dst_gpu_va, dst_gpu_va + byte_len)` (4-byte aligned), avoiding a `CCS -> BCS0` engine
/// switch and full LLC flush for small D2H/D2D transfers.
pub(crate) fn encode_mem_copy_ccs(
    src_gpu_va: u64,
    dst_gpu_va: u64,
    byte_len: usize,
    dst_is_vram: bool,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    if byte_len == 0
        || !byte_len.is_multiple_of(4)
        || !src_gpu_va.is_multiple_of(4)
        || !dst_gpu_va.is_multiple_of(4)
    {
        return Err(L0Error::InvalidArgument(format!(
            "inline CCS copy requires non-zero 4-byte aligned src=0x{src_gpu_va:x}, \
             dst=0x{dst_gpu_va:x}, len={byte_len}"
        )));
    }
    // Flush untyped data port / L1 / DC + CS stall so CS `MI_COPY_MEM_MEM` observes recent EU
    // writes without flushing the entire 16 MiB L3 to GDDR6.
    PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: true,
        command_streamer_stall_enable: true,
        ..Default::default()
    }
    .emit(out);
    for off in (0..byte_len).step_by(4) {
        let o = off as u64;
        MiCopyMemMem {
            destination_memory_address: dst_gpu_va + o,
            source_memory_address: src_gpu_va + o,
            ..Default::default()
        }
        .emit(out);
    }
    if dst_is_vram {
        encode_post_patch_barrier(out);
    }
    Ok(())
}

/// Encode a `PIPE_CONTROL` barrier that stalls the command streamer and invalidates
/// state/const/texture caches so subsequent `COMPUTE_WALKER`s observe prior BCS writes
/// without flushing the 16 MiB L3 out to GDDR6.
pub fn encode_post_patch_barrier(out: &mut Vec<u32>) {
    PipeControl {
        command_streamer_stall_enable: true,
        state_cache_invalidation_enable: true,
        constant_cache_invalidation_enable: true,
        texture_cache_invalidation_enable: true,
        dc_flush_enable: true,
        ..Default::default()
    }
    .emit(out);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecordedCcsState {
    has_dpas: bool,
    large_grf: bool,
    disable_eu_fusion: bool,
}

struct RecordedOp {
    /// Either a raw pre-encoded DWord sequence or a kernel launch requiring `GeneralStateBaseAddress`.
    kind: RecordedOpKind,
}

enum RecordedOpKind {
    RawDwords(Vec<u32>),
    Preamble {
        instruction_base_va: u64,
        state: RecordedCcsState,
    },
    Walker {
        dwords: Vec<u32>,
    },
}

/// Builder recording CCS kernel launches and zero-fills into a single pre-baked WC VRAM BO.
pub struct XePrebakedBuilder {
    gen: XeGen,
    instruction_base_va: u64,
    private_scratch_va: u64,
    ioh_bytes: Vec<u8>,
    ops: Vec<RecordedOp>,
    cmd_dwords_len: usize,
    last_state: Option<RecordedCcsState>,
    launch_count: usize,
    mode_switches: (usize, usize, usize),
    last_launch: Option<(usize, usize)>,
}

impl XePrebakedBuilder {
    /// Start recording a pre-baked CCS batch targeting `heap` and `private_scratch_va`.
    #[must_use]
    pub fn new(heap: &InstructionHeap, private_scratch_va: u64) -> Self {
        Self::with_instruction_base(heap.gen(), heap.gpu_va(), private_scratch_va)
    }

    /// Start recording a pre-baked `gen` CCS batch whose kernels are relative to `instruction_base_va`.
    #[must_use]
    pub(crate) fn with_instruction_base(
        gen: XeGen,
        instruction_base_va: u64,
        private_scratch_va: u64,
    ) -> Self {
        Self {
            gen,
            instruction_base_va,
            private_scratch_va,
            // Reserve first 64 B so valid `IndirectDataStartAddress` offsets are always non-zero.
            ioh_bytes: vec![0u8; BATCH_ALIGN],
            ops: Vec::new(),
            cmd_dwords_len: 0,
            last_state: None,
            launch_count: 0,
            mode_switches: (0, 0, 0),
            last_launch: None,
        }
    }

    /// `(ioh_offset, inline_data_byte_offset)` of the most recently recorded kernel launch.
    #[must_use]
    pub(crate) const fn last_launch_offsets(&self) -> Option<(usize, usize)> {
        self.last_launch
    }

    /// Record raw pre-encoded hardware command DWords (e.g. VRAM semaphore waits/signals or barriers).
    pub fn record_raw_dwords(&mut self, dwords: Vec<u32>) {
        self.cmd_dwords_len += dwords.len();
        self.ops.push(RecordedOp {
            kind: RecordedOpKind::RawDwords(dwords),
        });
    }

    /// Record an inline GPU zero-fill (`MI_STORE_DATA_IMM` + `PIPE_CONTROL`) at the current position.
    pub fn record_zero_fill(&mut self, dst_gpu_va: u64, byte_len: usize) -> L0Result<()> {
        let mut dw = Vec::with_capacity((byte_len / 8) * 5 + 6);
        encode_zero_fill_ccs(dst_gpu_va, byte_len, &mut dw)?;
        self.record_raw_dwords(dw);
        Ok(())
    }

    /// Record a kernel launch, returning relative patch locations for each requested
    /// `(arg_index, field_offset_in_arg)` `u32` field.
    pub fn record_kernel(
        &mut self,
        kernel: &LoadedKernel,
        group_size: [u32; 3],
        group_count: [u32; 3],
        args: &[XeKernelArg<'_>],
        patch_requests: &[(u32, usize)],
    ) -> L0Result<Vec<RelativePatchField>> {
        let payload = pack_kernel_payload(
            self.gen,
            kernel,
            group_size,
            group_count,
            args,
            self.private_scratch_va,
        )?;
        let ioh_offset = self.ioh_bytes.len();
        self.ioh_bytes.extend_from_slice(&payload.ioh_bytes);
        let aligned_end = align_up(self.ioh_bytes.len() as u64, BATCH_ALIGN as u64)
            .ok_or_else(|| L0Error::InvalidArgument("prebaked IOH overflow".into()))?
            as usize;
        self.ioh_bytes.resize(aligned_end, 0);

        let env = &kernel.ze_info.execution_env;
        let disable_eu_fusion = env.require_disable_eufusion
            || is_fused_eu_disabled_for_dpas(self.gen, env.has_dpas, group_size, group_count);
        let state = RecordedCcsState {
            has_dpas: env.has_dpas,
            large_grf: env.grf_count > 128,
            disable_eu_fusion,
        };
        if let Some(prev) = self.last_state {
            if prev != state {
                if prev.has_dpas != state.has_dpas {
                    self.mode_switches.0 += 1;
                }
                if prev.large_grf != state.large_grf {
                    self.mode_switches.1 += 1;
                }
                if prev.disable_eu_fusion != state.disable_eu_fusion {
                    self.mode_switches.2 += 1;
                }
                let mut sw = Vec::with_capacity(9);
                encode_ccs_mode_switch(
                    self.gen,
                    Some((prev.has_dpas, prev.large_grf, prev.disable_eu_fusion)),
                    state.has_dpas,
                    state.large_grf,
                    state.disable_eu_fusion,
                    &mut sw,
                );
                if !sw.is_empty() {
                    self.record_raw_dwords(sw);
                }
                self.last_state = Some(state);
            }
        } else {
            // Emit full `STATE_BASE_ADDRESS` preamble ONCE at the first kernel launch.
            let mut probe = Vec::with_capacity(40);
            encode_ccs_preamble(
                self.gen,
                self.instruction_base_va,
                0,
                state.has_dpas,
                state.large_grf,
                state.disable_eu_fusion,
                &mut probe,
            );
            self.cmd_dwords_len += probe.len();
            self.ops.push(RecordedOp {
                kind: RecordedOpKind::Preamble {
                    instruction_base_va: self.instruction_base_va,
                    state,
                },
            });
            self.last_state = Some(state);
        }

        let inline_data_byte_offset =
            self.cmd_dwords_len * 4 + walker_inline_data_byte_offset(self.gen);
        let mut walker_dw = Vec::with_capacity(LAUNCH_MAX_DWORDS);
        encode_compute_walker_with_sync(
            self.gen,
            kernel,
            &payload,
            ioh_offset as u32,
            group_size,
            group_count,
            false,
            &mut walker_dw,
        );
        self.cmd_dwords_len += walker_dw.len();
        self.ops.push(RecordedOp {
            kind: RecordedOpKind::Walker { dwords: walker_dw },
        });
        self.launch_count += 1;
        self.last_launch = Some((ioh_offset, inline_data_byte_offset));

        let mut patches = Vec::with_capacity(patch_requests.len());
        for &(arg_idx, field_off) in patch_requests {
            patches.push(locate_byvalue_u32_field(
                kernel,
                arg_idx,
                field_off,
                ioh_offset,
                inline_data_byte_offset,
            )?);
        }
        Ok(patches)
    }

    /// Number of kernel launches recorded so far.
    #[must_use]
    pub const fn launch_count(&self) -> usize {
        self.launch_count
    }

    /// Materialize a standalone WC-mapped VRAM pre-baked batch executable via single `DRM_IOCTL_XE_EXEC`.
    pub fn finish_standalone(
        self,
        device: &XeDevice,
        rel_patches: &[RelativePatchField],
    ) -> L0Result<(XePrebakedBatch, Vec<XePatchSlot>)> {
        let fence_page = XeFencePage::new(device)?;
        let fence_va = fence_page.batch_fence_gpu_va();
        let mut fence_imm_byte_offset = 0;
        let mut batch = self.materialize(device, |cmd_offset, cmd_dwords| {
            encode_ccs_full_flush(cmd_dwords);
            // `MI_STORE_DATA_IMM` immediate_data qword starts at DW 3 of the 5-DW packet.
            fence_imm_byte_offset = cmd_offset + (cmd_dwords.len() + 3) * 4;
            encode_fence_and_end(fence_va, 0, cmd_dwords);
        })?;
        batch.fence = Some((fence_page, fence_imm_byte_offset));
        let slots = rel_patches
            .iter()
            .map(|rel| batch.patch_slot(rel))
            .collect();
        Ok((batch, slots))
    }

    /// Materialize a second-level batch (ending in `MI_BATCH_BUFFER_END`) that a first-level
    /// stream batch calls via `MI_BATCH_BUFFER_START`.
    pub(crate) fn finish_second_level(self, device: &XeDevice) -> L0Result<XePrebakedBatch> {
        self.materialize(device, |_, cmd_dwords| {
            MiBatchBufferEnd::default().emit(cmd_dwords);
        })
    }

    fn materialize(
        self,
        device: &XeDevice,
        tail: impl FnOnce(usize, &mut Vec<u32>),
    ) -> L0Result<XePrebakedBatch> {
        let cmd_offset = align_up(self.ioh_bytes.len() as u64, BATCH_ALIGN as u64)
            .ok_or_else(|| L0Error::InvalidArgument("prebaked cmd offset overflow".into()))?
            as usize;
        // Final byte length: IOH + cmd_dwords + end-of-batch LLC flush (6 DW) + fence/end (6 DW).
        let tail_dwords = 12;
        let total_bytes = cmd_offset + (self.cmd_dwords_len + tail_dwords) * 4;
        let mut bo = XeBuffer::alloc_vram_with_options(
            device,
            total_bytes,
            device.info().pat().uc,
            VRAM_ALIGN_2MIB,
            true,
            true,
        )?;
        let bo_va = bo.gpu_va();

        let mut cmd_dwords = Vec::with_capacity(self.cmd_dwords_len + tail_dwords);
        for op in self.ops {
            match op.kind {
                RecordedOpKind::RawDwords(dw) | RecordedOpKind::Walker { dwords: dw } => {
                    cmd_dwords.extend_from_slice(&dw);
                }
                RecordedOpKind::Preamble {
                    instruction_base_va,
                    state,
                } => {
                    encode_ccs_batch_preamble(
                        self.gen,
                        instruction_base_va,
                        bo_va,
                        CcsMode {
                            has_dpas: state.has_dpas,
                            large_grf: state.large_grf,
                            disable_eu_fusion: state.disable_eu_fusion,
                        },
                        CcsCachePolicy::InvalidateAll,
                        true,
                        &mut cmd_dwords,
                    );
                }
            }
        }
        tail(cmd_offset, &mut cmd_dwords);
        bo.write_bytes(0, &self.ioh_bytes)?;
        bo.write_dwords(cmd_offset, &cmd_dwords)?;
        super::dispatch::cpu_wc_store_fence();

        Ok(XePrebakedBatch {
            device: device.clone(),
            bo,
            fence: None,
            cmd_offset,
            launch_count: self.launch_count,
            mode_switches: self.mode_switches,
            timeout_ns: DEFAULT_WAIT_TIMEOUT_NS,
        })
    }
}

/// Pre-baked CCS command + IOH buffer resident in CPU-visible WC-mapped VRAM.
pub struct XePrebakedBatch {
    device: XeDevice,
    bo: XeBuffer,
    /// Standalone fence page + byte offset of the in-batch fence immediate (`None` for
    /// second-level batches, which complete inside their caller's batch).
    fence: Option<(XeFencePage, usize)>,
    cmd_offset: usize,
    launch_count: usize,
    mode_switches: (usize, usize, usize),
    timeout_ns: i64,
}

impl XePrebakedBatch {
    /// Bound GPU VA of the command buffer entry point inside this pre-baked BO.
    #[must_use]
    pub(crate) const fn cmd_gpu_va(&self) -> u64 {
        self.bo.gpu_va() + self.cmd_offset as u64
    }

    /// Number of kernel launches baked into this batch.
    #[must_use]
    pub const fn launch_count(&self) -> usize {
        self.launch_count
    }

    /// Mid-batch CCS mode switch counts `(dpas_switches, large_grf_switches, cfe_switches)`.
    #[must_use]
    pub const fn mode_switches(&self) -> (usize, usize, usize) {
        self.mode_switches
    }

    /// Resolve a builder-relative patch location to an absolute slot inside this batch.
    #[must_use]
    pub(crate) fn patch_slot(&self, rel: &RelativePatchField) -> XePatchSlot {
        let byte_offset = if rel.in_cmd_stream {
            self.cmd_offset + rel.region_byte_offset
        } else {
            rel.region_byte_offset
        };
        XePatchSlot {
            byte_offset,
            gpu_va: self.bo.gpu_va() + byte_offset as u64,
        }
    }

    /// Overwrite `bytes` at `slot` in the WC-mapped BO (caller ensures no replay is in flight).
    pub(crate) fn patch_bytes(&mut self, slot: XePatchSlot, bytes: &[u8]) -> L0Result<()> {
        self.bo.write_bytes(slot.byte_offset, bytes)
    }

    /// Patch a 4-byte (`u32`) scalar directly into the WC-mapped VRAM BO in-place.
    #[inline]
    pub fn patch_u32(&mut self, slot: XePatchSlot, value: u32) -> L0Result<()> {
        let ptr = self
            .bo
            .cpu_ptr()
            .ok_or_else(|| L0Error::InvalidArgument("prebaked BO is not CPU-mapped".into()))?;
        if slot.byte_offset + 4 > self.bo.size() || !slot.byte_offset.is_multiple_of(4) {
            return Err(L0Error::InvalidArgument(format!(
                "patch slot offset {} out of bounds for size {}",
                slot.byte_offset,
                self.bo.size()
            )));
        }
        // SAFETY: `slot.byte_offset` is verified 4-byte aligned and within `self.bo.size()`;
        // `&mut self` guarantees exclusive CPU access before submission.
        unsafe {
            ptr.add(slot.byte_offset)
                .cast::<u32>()
                .write_volatile(value);
        }
        Ok(())
    }

    /// Submit this standalone pre-baked CCS batch asynchronously, returning its fence sequence number.
    pub fn submit_async(&mut self) -> L0Result<u64> {
        let cmd_va = self.cmd_gpu_va();
        let (fence_page, imm_offset) = self.fence.as_mut().ok_or_else(standalone_only)?;
        let seq = fence_page.next_seq();
        self.bo.write_bytes(*imm_offset, &seq.to_le_bytes())?;
        fence_page.submit_async(&self.device, self.device.ccs_queue_id(), cmd_va, seq)?;
        Ok(seq)
    }

    /// Block until `seq` returned by [`Self::submit_async`] completes on the CCS queue.
    pub fn wait(&self, seq: u64) -> L0Result<()> {
        let (fence_page, _) = self.fence.as_ref().ok_or_else(standalone_only)?;
        fence_page.wait(
            &self.device,
            self.device.ccs_queue_id(),
            seq,
            self.timeout_ns,
        )
    }

    /// Submit this standalone pre-baked batch via a single `DRM_IOCTL_XE_EXEC` and wait on `WAIT_USER_FENCE`.
    pub fn exec_and_wait(&mut self) -> L0Result<()> {
        let seq = self.submit_async()?;
        self.wait(seq)
    }
}

fn standalone_only() -> L0Error {
    L0Error::InvalidArgument(
        "second-level prebaked batches run only via MI_BATCH_BUFFER_START".into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::zebin::{parse_ze_info, ZeKernelInfo};

    fn make_pod_kernel(inline_size: u32) -> LoadedKernel {
        let yaml = format!(
            r"---
version: '1.74'
kernels:
  - name: test_pod_patch
    execution_env:
      grf_count: 128
      simd_size: 1
      inline_data_payload_size: {inline_size}
    payload_arguments:
      - arg_type: arg_byvalue
        offset: 0
        size: 112
        arg_index: 0
        source_offset: 0
"
        );
        let ze_info: ZeKernelInfo = parse_ze_info(&yaml).expect("yaml").kernels.remove(0);
        let explicit_schemas = ze_info.arg_schemas().expect("schemas");
        let implicit_args = ze_info.implicit_args().expect("implicit");
        LoadedKernel {
            name: ze_info.name.clone(),
            text_offset: 256,
            text_size: 512,
            ze_info,
            explicit_schemas,
            implicit_args,
            cross_thread_size: 128,
        }
    }

    #[test]
    fn locates_byvalue_fields_in_ioh_and_inline_data() {
        let k_ioh = make_pod_kernel(0);
        let f = locate_byvalue_u32_field(&k_ioh, 0, 84, 512, 1024).expect("ioh field");
        assert!(!f.in_cmd_stream);
        assert_eq!(f.region_byte_offset, 512 + 84);

        let k_inline = make_pod_kernel(32);
        let f_in = locate_byvalue_u32_field(&k_inline, 0, 12, 512, 1024).expect("inline field");
        assert!(f_in.in_cmd_stream);
        assert_eq!(f_in.region_byte_offset, 1024 + 12);

        let f_rem = locate_byvalue_u32_field(&k_inline, 0, 84, 512, 1024).expect("ioh remainder");
        assert!(!f_rem.in_cmd_stream);
        assert_eq!(f_rem.region_byte_offset, 512 + (84 - 32));
    }

    #[test]
    fn encodes_zero_fill_and_inline_write_ccs_dwords_cleanly() {
        let mut dw = Vec::new();
        encode_zero_fill_ccs(0x10_0020_0000, 32, &mut dw).expect("zero fill");
        // 4 QWords * 5 DW (`MI_STORE_DATA_IMM`) + 6 DW (`PIPE_CONTROL`) = 26 DW.
        assert_eq!(dw.len(), 26);
        let mut dw4 = Vec::new();
        encode_zero_fill_ccs(0x1004, 12, &mut dw4).expect("4B-aligned zero fill");
        // 4B head (4 DW) + 8B aligned QWord (5 DW) + PIPE_CONTROL (6 DW) = 15 DW.
        assert_eq!(dw4.len(), 15);
        assert!(encode_zero_fill_ccs(0x1002, 32, &mut dw).is_err());

        let mut wdw = Vec::new();
        let payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        encode_inline_write_ccs(0x10_0020_0000, &payload, &mut wdw).expect("inline write");
        assert_eq!(wdw.len(), 11);
        assert_eq!(wdw[3], 0x4433_2211);
        assert_eq!(wdw[4], 0x8877_6655);
        let mut wdw4 = Vec::new();
        encode_inline_write_ccs(0x10_0020_0000, &payload[..4], &mut wdw4).expect("4B write");
        // 1 DWord store (4 DW) + PIPE_CONTROL (6 DW) = 10 DW.
        assert_eq!(wdw4.len(), 10);
        assert_eq!(wdw4[3], 0x4433_2211);
        assert!(encode_inline_write_ccs(0x10_0020_0000, &payload[..3], &mut wdw).is_err());
    }

    #[test]
    fn locates_multi_slice_byvalue_and_pointer_arg_slices() {
        let yaml = r"---
version: '1.74'
kernels:
  - name: test_multi_slice
    execution_env:
      grf_count: 128
      simd_size: 1
      inline_data_payload_size: 32
    payload_arguments:
      - arg_type: arg_bypointer
        offset: 8
        size: 8
        arg_index: 0
        addrspace: global
      - arg_type: arg_byvalue
        offset: 16
        size: 16
        arg_index: 1
        source_offset: 0
      - arg_type: arg_byvalue
        offset: 32
        size: 24
        arg_index: 1
        source_offset: 16
";
        let ze_info: ZeKernelInfo = parse_ze_info(yaml).expect("yaml").kernels.remove(0);
        let explicit_schemas = ze_info.arg_schemas().expect("schemas");
        let implicit_args = ze_info.implicit_args().expect("implicit");
        let k = LoadedKernel {
            name: ze_info.name.clone(),
            text_offset: 256,
            text_size: 512,
            ze_info,
            explicit_schemas,
            implicit_args,
            cross_thread_size: 64,
        };
        let ptr_slices = locate_arg_slices(&k, 0, 512, 1024).expect("ptr slices");
        assert_eq!(ptr_slices.len(), 1);
        assert!(ptr_slices[0].0.in_cmd_stream);
        assert_eq!(ptr_slices[0].0.region_byte_offset, 1024 + 8);
        assert_eq!(ptr_slices[0].1, 0..8);

        let pod_slices = locate_arg_slices(&k, 1, 512, 1024).expect("pod slices");
        assert_eq!(pod_slices.len(), 2);
        assert!(pod_slices[0].0.in_cmd_stream);
        assert_eq!(pod_slices[0].0.region_byte_offset, 1024 + 16);
        assert_eq!(pod_slices[0].1, 0..16);
        assert!(!pod_slices[1].0.in_cmd_stream);
        assert_eq!(pod_slices[1].0.region_byte_offset, 512);
        assert_eq!(pod_slices[1].1, 16..40);
        assert!(locate_arg_slices(&k, 9, 512, 1024).is_err());
    }
}
