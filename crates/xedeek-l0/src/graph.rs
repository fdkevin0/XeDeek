//! Regular `IN_ORDER` command-list graph recording and replay primitives (`XeDirect` and
//! `LevelZero` backends).
//!
//! Records a sequence of ESIMD kernel launches, barriers, and DMA copies once into a closed
//! graph (`XePrebakedBatch` second-level batch under `XeDirect`, or a closed `IN_ORDER` Level
//! Zero command list) and replays the entire sequence via either:
//! - [`CommandListGraph::replay_on_immediate`] (`MI_BATCH_BUFFER_START` under `XeDirect`, or
//!   `zeCommandListImmediateAppendCommandListsExp` under Level Zero), or
//! - [`CommandQueue::execute`] (`XeStreamQueue` under `XeDirect`, or
//!   `zeCommandQueueExecuteCommandLists` under Level Zero).
//!
//! Recorded graphs track [`ArenaId`] generations of all bound arenas/buffers so stale pointers
//! after [`crate::DeviceArena::reset`] are rejected before replay.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::catalog::ComputeSink;
use crate::cmdlist::{
    append_barrier_raw, append_copy_raw, append_fill_zero_raw, append_launch_raw,
    record_list_submit, resolve_arena_d2d_addrs, validate_copy_range, validate_fill_range,
    validate_launch, xe_only, xe_sync, ImmediateList, QueueKind,
};
use crate::context::{L0Context, ListSync};
use crate::error::{ze_check, L0Error, L0Result};
use crate::event::Event;
use crate::ffi::{
    ze_command_list_desc_t, ze_command_list_handle_t, ze_command_queue_desc_t,
    ze_command_queue_handle_t, ze_mutable_command_id_exp_desc_t,
    ze_mutable_command_list_exp_desc_t, ze_mutable_commands_exp_desc_t,
    ze_mutable_kernel_argument_exp_desc_t, PfnZeCommandListGetNextCommandIdExp,
    PfnZeCommandListImmediateAppendCommandListsExp, PfnZeCommandListUpdateMutableCommandsExp,
    ZE_COMMAND_LIST_FLAG_IN_ORDER, ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
    ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
    ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS, ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC,
    ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC, ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC,
    ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC,
};
use crate::memory::typed_buf::ArenaId;
use crate::memory::{ArenaAlloc, DeviceArena, DeviceBuffer, GpuSpan, PinnedHostBuffer};
use crate::module::{GroupCount, GroupSize, Kernel, LaunchArgs, LaunchTarget};
use crate::pack::zebin::ZeArgKind;
use crate::xe_direct::dispatch::cpu_wc_store_fence;
use crate::xe_direct::packets_gen::PipeControl;
use crate::xe_direct::prebaked::locate_arg_slices;
use crate::xe_direct::stream::{XeStreamQueue, INLINE_CCS_FILL_MAX_BYTES};
use crate::xe_direct::sync::{
    encode_signal, encode_timestamp, encode_wait, XeEngine, XeSignal, XeWait,
};
use crate::xe_direct::{
    LoadedKernel, XeBufferPlacement, XeGen, XePrebakedBatch, XePrebakedBuilder,
};

/// Lifecycle state of a recordable [`CommandListGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphState {
    /// Open for appending commands (`zeCommandListCreate` / after `zeCommandListReset`).
    Open,
    /// Closed and ready for repeated GPU replay (`zeCommandListClose`).
    Closed,
}

impl GraphState {
    pub(crate) fn ensure_open(self, op: &str) -> L0Result<()> {
        if self != Self::Open {
            return Err(L0Error::InvalidArgument(format!(
                "cannot {op} on a closed CommandListGraph; call reset() first"
            )));
        }
        Ok(())
    }

    pub(crate) fn ensure_closed(self, op: &str) -> L0Result<()> {
        if self != Self::Closed {
            return Err(L0Error::InvalidArgument(format!(
                "cannot {op} on an open CommandListGraph; call close() first"
            )));
        }
        Ok(())
    }
}

/// Offline-verifiable [`ArenaId`] generation binding set attached to a recorded graph.
///
/// Captures every [`ArenaId`] whose USM virtual addresses were baked into recorded command-list
/// arguments and validates prior to replay that none of those arenas have been reset or replaced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphArenaBindings {
    arenas: Vec<ArenaId>,
}

impl GraphArenaBindings {
    /// Create an empty arena binding tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self { arenas: Vec::new() }
    }

    /// Record `id` as referenced by the graph (idempotent).
    pub fn bind(&mut self, id: ArenaId) {
        if !self.arenas.contains(&id) {
            self.arenas.push(id);
        }
    }

    /// Clear all recorded arena bindings (called on [`CommandListGraph::reset`]).
    pub fn clear(&mut self) {
        self.arenas.clear();
    }

    /// Borrow all distinct [`ArenaId`]s bound to this graph.
    #[inline]
    #[must_use]
    pub fn bound_ids(&self) -> &[ArenaId] {
        &self.arenas
    }

    /// Verify every bound [`ArenaId`] is present in `live_ids`.
    pub fn verify_all_live(&self, live_ids: &[ArenaId]) -> L0Result<()> {
        for &bound in &self.arenas {
            if !live_ids.contains(&bound) {
                return Err(L0Error::InvalidArgument(format!(
                    "graph references stale or missing {bound} (arena reset or swapped before replay)"
                )));
            }
        }
        Ok(())
    }
}

/// Single mutable kernel argument patch targeting a recorded command ID in a mutable graph.
#[derive(Debug, Clone, Copy)]
pub struct MutableKernelArgUpdate<'a> {
    /// Command identifier returned by [`CommandListGraph::next_mutable_arg_command_id`].
    pub command_id: u64,
    /// Zero-based kernel argument index to patch.
    pub arg_index: u32,
    /// Raw little-endian bytes of the new argument value (must match original argument size).
    pub value_bytes: &'a [u8],
}

fn validate_mutable_updates(updates: &[MutableKernelArgUpdate<'_>]) -> L0Result<()> {
    for (idx, upd) in updates.iter().enumerate() {
        if upd.value_bytes.is_empty() {
            return Err(L0Error::InvalidArgument(format!(
                "mutable kernel arg update [{idx}] (cmd={}, arg={}) has empty value_bytes",
                upd.command_id, upd.arg_index
            )));
        }
    }
    Ok(())
}

enum QueueImpl {
    Ze(ze_command_queue_handle_t),
    Xe(Box<RefCell<XeStreamQueue>>),
}

/// Safe RAII wrapper over an in-order asynchronous regular command queue.
///
/// Executes closed regular [`CommandListGraph`] instances via `XeStreamQueue` (`XeDirect`) or
/// `zeCommandQueueExecuteCommandLists` (`LevelZero`).
pub struct CommandQueue {
    ctx: L0Context,
    imp: QueueImpl,
    ordinal: u32,
    sync: Arc<ListSync>,
    replays: u64,
}

// SAFETY: Command queues require external synchronization for concurrent submissions;
// `&mut self` on `execute` enforces single-writer access at compile time.
unsafe impl Send for CommandQueue {}

impl fmt::Debug for CommandQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandQueue")
            .field("ordinal", &self.ordinal)
            .field("replays", &self.replays)
            .finish_non_exhaustive()
    }
}

impl CommandQueue {
    /// Create a new `IN_ORDER` asynchronous compute command queue on the primary compute ordinal.
    pub fn new_compute(ctx: &L0Context) -> L0Result<Self> {
        Self::with_ordinal(ctx, ctx.queue_ordinals().compute, 0)
    }

    /// Create a new `IN_ORDER` asynchronous command queue targeting explicit `ordinal` and `index`.
    pub fn with_ordinal(ctx: &L0Context, ordinal: u32, index: u32) -> L0Result<Self> {
        let imp = match ctx.xe() {
            Some(xe) => QueueImpl::Xe(Box::new(RefCell::new(XeStreamQueue::new(
                xe,
                XeEngine::Ccs,
            )?))),
            None => QueueImpl::Ze(ze_create_command_queue(ctx, ordinal, index)?),
        };
        Ok(Self {
            ctx: ctx.clone(),
            imp,
            ordinal,
            sync: ctx.inner.sync.register_list(),
            replays: 0,
        })
    }

    /// Hardware queue group ordinal backing this queue.
    #[inline]
    #[must_use]
    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Total number of graph replays submitted to this queue.
    #[inline]
    #[must_use]
    pub const fn replay_count(&self) -> u64 {
        self.replays
    }

    /// Submit a closed [`CommandListGraph`] for asynchronous execution on this queue.
    pub fn execute(&mut self, graph: &CommandListGraph) -> L0Result<()> {
        graph.ensure_replayable_in(&self.ctx, self.ordinal)?;
        graph.submit_on_queue(&self.ctx, &mut self.imp)?;
        record_list_submit(&self.ctx, &self.sync, None);
        self.replays = self.replays.saturating_add(1);
        if graph.launch_count > 0 {
            self.ctx
                .inner
                .flushed_kernel_launches
                .fetch_add(graph.launch_count as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Block the host until every command list submitted to this queue has completed.
    pub fn synchronize(&self) -> L0Result<()> {
        match &self.imp {
            QueueImpl::Ze(q) => {
                let ze = self.ctx.ze()?;
                // SAFETY: `q` is a live command queue owned by `self`.
                let rc = unsafe { (ze.lib.ze_command_queue_synchronize)(*q, u64::MAX) };
                ze_check("zeCommandQueueSynchronize", rc)?;
            }
            QueueImpl::Xe(stream) => stream.borrow_mut().synchronize()?,
        }
        self.sync.mark_all_completed();
        Ok(())
    }
}

fn ze_create_command_queue(
    ctx: &L0Context,
    ordinal: u32,
    index: u32,
) -> L0Result<ze_command_queue_handle_t> {
    let ze = ctx.ze()?;
    let desc = ze_command_queue_desc_t {
        stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        p_next: ptr::null(),
        ordinal,
        index,
        flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
        mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
    };
    let mut handle: ze_command_queue_handle_t = ptr::null_mut();
    // SAFETY: `ze.context` and `ze.device` are live handles; `desc` and `handle` pointers are valid.
    let rc = unsafe {
        (ze.lib.ze_command_queue_create)(ze.context, ze.device, &raw const desc, &raw mut handle)
    };
    ze_check("zeCommandQueueCreate", rc)?;
    Ok(handle)
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        if let (QueueImpl::Ze(q), Ok(ze)) = (&self.imp, self.ctx.ze()) {
            // SAFETY: `q` is live and exclusively owned by `self`; drain before destroying.
            unsafe {
                let _ = (ze.lib.ze_command_queue_synchronize)(*q, u64::MAX);
                let _ = (ze.lib.ze_command_queue_destroy)(*q);
            }
        }
        self.sync.mark_all_completed();
    }
}

struct ZeGraph {
    handle: ze_command_list_handle_t,
    immediate_append_fn: Option<PfnZeCommandListImmediateAppendCommandListsExp>,
    next_cmd_id_fn: Option<PfnZeCommandListGetNextCommandIdExp>,
    update_mutable_fn: Option<PfnZeCommandListUpdateMutableCommandsExp>,
}

enum XeGraphSegment {
    OpenCcs(XePrebakedBuilder),
    ClosedCcs(XePrebakedBatch),
    BcsCopy {
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        len: usize,
        signal: Option<XeSignal>,
        wait: Vec<XeWait>,
    },
    BcsFillZero {
        dst_va: u64,
        len: usize,
        signal: Option<XeSignal>,
        wait: Vec<XeWait>,
    },
}

struct MutableLaunchRecord {
    segment_idx: usize,
    kernel: Arc<LoadedKernel>,
    ioh_offset: usize,
    inline_data_byte_offset: usize,
}

struct XeGraph {
    gen: XeGen,
    instruction_base_va: u64,
    private_scratch_va: u64,
    segments: Vec<XeGraphSegment>,
    next_cmd_id: u64,
    pending_cmd_id: Option<u64>,
    mutable_launches: HashMap<u64, MutableLaunchRecord>,
}

impl XeGraph {
    fn new(gen: XeGen, instruction_base_va: u64, private_scratch_va: u64) -> Self {
        Self {
            gen,
            instruction_base_va,
            private_scratch_va,
            segments: Vec::new(),
            next_cmd_id: 1,
            pending_cmd_id: None,
            mutable_launches: HashMap::new(),
        }
    }

    fn active_ccs_builder(&mut self) -> (usize, &mut XePrebakedBuilder) {
        if !matches!(self.segments.last(), Some(XeGraphSegment::OpenCcs(_))) {
            self.segments.push(XeGraphSegment::OpenCcs(
                XePrebakedBuilder::with_instruction_base(
                    self.gen,
                    self.instruction_base_va,
                    self.private_scratch_va,
                ),
            ));
        }
        let idx = self.segments.len() - 1;
        let Some(XeGraphSegment::OpenCcs(builder)) = self.segments.last_mut() else {
            unreachable!("just pushed OpenCcs")
        };
        (idx, builder)
    }

    fn close(&mut self, ctx: &L0Context) -> L0Result<()> {
        let device = ctx
            .xe()
            .ok_or_else(|| xe_only("xe_direct graph close"))?
            .device();
        self.pending_cmd_id = None;
        let prev = std::mem::take(&mut self.segments);
        self.segments = prev
            .into_iter()
            .map(|seg| match seg {
                XeGraphSegment::OpenCcs(builder) => Ok(XeGraphSegment::ClosedCcs(
                    builder.finish_second_level(device)?,
                )),
                other => Ok(other),
            })
            .collect::<L0Result<_>>()?;
        Ok(())
    }

    fn reset(&mut self) {
        self.segments.clear();
        self.mutable_launches.clear();
        self.pending_cmd_id = None;
        self.next_cmd_id = 1;
    }

    fn reserve_cmd_id(&mut self) -> u64 {
        let cmd_id = self.next_cmd_id;
        self.next_cmd_id += 1;
        self.pending_cmd_id = Some(cmd_id);
        cmd_id
    }

    fn record_barrier(&mut self, sig: Option<&XeSignal>, waits: &[XeWait]) {
        let gen = self.gen;
        let (_, builder) = self.active_ccs_builder();
        let mut dw = Vec::with_capacity(waits.len() * 10 + 32);
        for w in waits {
            encode_wait(gen, XeEngine::Ccs, w, &mut dw);
        }
        PipeControl {
            hdc_pipeline_flush_enable: true,
            untyped_data_port_cache_flush_enable: true,
            command_streamer_stall_enable: true,
            ..Default::default()
        }
        .emit(&mut dw);
        if let Some(sig) = sig {
            encode_signal(XeEngine::Ccs, sig, &mut dw);
        }
        builder.record_raw_dwords(dw);
    }

    fn record_copy(
        &mut self,
        dst: (u64, XeBufferPlacement),
        src: (u64, XeBufferPlacement),
        len: usize,
        signal: Option<XeSignal>,
        wait: Vec<XeWait>,
    ) {
        self.segments.push(XeGraphSegment::BcsCopy {
            dst,
            src,
            len,
            signal,
            wait,
        });
    }

    fn record_fill_zero(
        &mut self,
        dst_va: u64,
        len: usize,
        signal: Option<XeSignal>,
        wait: Vec<XeWait>,
    ) -> L0Result<()> {
        if len <= INLINE_CCS_FILL_MAX_BYTES && dst_va.is_multiple_of(8) && len.is_multiple_of(8) {
            let gen = self.gen;
            let (_, builder) = self.active_ccs_builder();
            if !wait.is_empty() || signal.as_ref().and_then(|s| s.timestamp_va).is_some() {
                let mut pre = Vec::with_capacity(wait.len() * 10 + 6);
                for w in &wait {
                    encode_wait(gen, XeEngine::Ccs, w, &mut pre);
                }
                if let Some(ts) = signal.as_ref().and_then(|s| s.timestamp_va) {
                    encode_timestamp(XeEngine::Ccs, ts, &mut pre);
                }
                builder.record_raw_dwords(pre);
            }
            builder.record_zero_fill(dst_va, len)?;
            if let Some(sig) = signal.as_ref() {
                let mut post = Vec::with_capacity(24);
                encode_signal(XeEngine::Ccs, sig, &mut post);
                builder.record_raw_dwords(post);
            }
            return Ok(());
        }
        self.segments.push(XeGraphSegment::BcsFillZero {
            dst_va,
            len,
            signal,
            wait,
        });
        Ok(())
    }

    fn record_launch(
        &mut self,
        loaded: &Arc<LoadedKernel>,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
        sig: Option<&XeSignal>,
        waits: &[XeWait],
    ) -> L0Result<()> {
        let xe_args = args.to_xe_args()?;
        let pending_id = self.pending_cmd_id.take();
        let gen = self.gen;
        let (seg_idx, builder) = self.active_ccs_builder();
        if !waits.is_empty() || sig.and_then(|s| s.timestamp_va).is_some() {
            let mut pre = Vec::with_capacity(waits.len() * 10 + 6);
            for w in waits {
                encode_wait(gen, XeEngine::Ccs, w, &mut pre);
            }
            if let Some(ts) = sig.and_then(|s| s.timestamp_va) {
                encode_timestamp(XeEngine::Ccs, ts, &mut pre);
            }
            builder.record_raw_dwords(pre);
        }
        let _ = builder.record_kernel(
            loaded,
            [group_size.x, group_size.y, group_size.z],
            [group_count.x, group_count.y, group_count.z],
            &xe_args,
            &[],
        )?;
        let launch_offsets = builder.last_launch_offsets();
        if let Some(sig) = sig {
            let mut post = Vec::with_capacity(24);
            encode_signal(XeEngine::Ccs, sig, &mut post);
            builder.record_raw_dwords(post);
        }
        if let (Some(cmd_id), Some((ioh_offset, inline_data_byte_offset))) =
            (pending_id, launch_offsets)
        {
            self.mutable_launches.insert(
                cmd_id,
                MutableLaunchRecord {
                    segment_idx: seg_idx,
                    kernel: Arc::clone(loaded),
                    ioh_offset,
                    inline_data_byte_offset,
                },
            );
        }
        Ok(())
    }

    fn update_mutable_args(&mut self, updates: &[MutableKernelArgUpdate<'_>]) -> L0Result<()> {
        for upd in updates {
            let rec = self.mutable_launches.get(&upd.command_id).ok_or_else(|| {
                L0Error::InvalidArgument(format!(
                    "unknown mutable command_id {} in CommandListGraph",
                    upd.command_id
                ))
            })?;
            let schema = rec
                .kernel
                .explicit_schemas
                .get(upd.arg_index as usize)
                .ok_or_else(|| {
                    L0Error::InvalidArgument(format!(
                        "kernel `{}` has no arg_index {}",
                        rec.kernel.name, upd.arg_index
                    ))
                })?;
            let expected_len = match schema.kind {
                ZeArgKind::DevicePtr { byte_size } | ZeArgKind::ByValue { byte_size } => {
                    byte_size as usize
                }
                ZeArgKind::LocalMem => {
                    return Err(L0Error::InvalidArgument(format!(
                        "cannot patch dynamic local_mem arg {} on `{}`",
                        upd.arg_index, rec.kernel.name
                    )));
                }
            };
            if upd.value_bytes.len() > expected_len {
                return Err(L0Error::InvalidArgument(format!(
                    "mutable arg {} on `{}` expects <= {expected_len} B, got {} B",
                    upd.arg_index,
                    rec.kernel.name,
                    upd.value_bytes.len()
                )));
            }
            let slices = locate_arg_slices(
                &rec.kernel,
                upd.arg_index,
                rec.ioh_offset,
                rec.inline_data_byte_offset,
            )?;
            let Some(XeGraphSegment::ClosedCcs(batch)) = self.segments.get_mut(rec.segment_idx)
            else {
                return Err(L0Error::InvalidArgument(
                    "mutable command does not reference a closed CCS batch".into(),
                ));
            };
            // Match Level Zero `zeCommandListUpdateMutableCommandsExp`: patching `N <= arg_size`
            // bytes updates the leading `N` little-endian bytes of the argument payload.
            for (rel, src_range) in slices {
                let copy_end = src_range.end.min(upd.value_bytes.len());
                if src_range.start < copy_end {
                    let slot = batch.patch_slot(&rel);
                    batch.patch_bytes(slot, &upd.value_bytes[src_range.start..copy_end])?;
                }
            }
        }
        cpu_wc_store_fence();
        Ok(())
    }

    fn replay_on_stream(
        &self,
        stream: &mut XeStreamQueue,
        signal: Option<&XeSignal>,
        wait: &[XeWait],
    ) -> L0Result<()> {
        let last_idx = self.segments.len().saturating_sub(1);
        for (idx, seg) in self.segments.iter().enumerate() {
            let ext_wait = if idx == 0 { wait } else { &[] };
            let ext_sig = if idx == last_idx { signal } else { None };
            match seg {
                XeGraphSegment::ClosedCcs(batch) => {
                    stream.execute_second_level(batch.cmd_gpu_va(), ext_sig, ext_wait)?;
                }
                XeGraphSegment::BcsCopy {
                    dst,
                    src,
                    len,
                    signal: rec_sig,
                    wait: rec_wait,
                } => {
                    let combined_wait: Vec<XeWait> =
                        ext_wait.iter().chain(rec_wait.iter()).copied().collect();
                    let sig = ext_sig.or(rec_sig.as_ref());
                    stream.copy(*dst, *src, *len, sig, &combined_wait)?;
                }
                XeGraphSegment::BcsFillZero {
                    dst_va,
                    len,
                    signal: rec_sig,
                    wait: rec_wait,
                } => {
                    let combined_wait: Vec<XeWait> =
                        ext_wait.iter().chain(rec_wait.iter()).copied().collect();
                    let sig = ext_sig.or(rec_sig.as_ref());
                    stream.fill_zero(*dst_va, *len, sig, &combined_wait)?;
                }
                XeGraphSegment::OpenCcs(_) => {
                    return Err(L0Error::InvalidArgument(
                        "cannot replay unclosed xe_direct graph segment".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

enum GraphImpl {
    Ze(ZeGraph),
    Xe(XeGraph),
}

/// Safe RAII wrapper over a recordable, replayable `IN_ORDER` command-list graph.
///
/// Implements [`ComputeSink`] while in [`GraphState::Open`] so existing `xedeek-l0` kernel
/// facades (`W4a16Kernels`, `MiscKernels`, `AttnKernels`, `MoeKernels`, etc.) can record
/// directly into a graph with zero kernel-launcher duplication.
pub struct CommandListGraph {
    ctx: L0Context,
    imp: GraphImpl,
    ordinal: u32,
    state: GraphState,
    mutable: bool,
    launch_count: usize,
    command_count: usize,
    arena_bindings: GraphArenaBindings,
}

// SAFETY: Command lists require external synchronization for concurrent appends/updates;
// `&mut self` on recording/mutation methods enforces single-writer access at compile time.
unsafe impl Send for CommandListGraph {}

impl fmt::Debug for CommandListGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandListGraph")
            .field("ordinal", &self.ordinal)
            .field("state", &self.state)
            .field("mutable", &self.mutable)
            .field("launch_count", &self.launch_count)
            .field("command_count", &self.command_count)
            .field("bound_arenas", &self.arena_bindings.bound_ids().len())
            .finish_non_exhaustive()
    }
}

impl CommandListGraph {
    /// Create a new open regular `IN_ORDER` compute command list ready for recording.
    pub fn new_in_order(ctx: &L0Context) -> L0Result<Self> {
        Self::create(ctx, ctx.queue_ordinals().compute, false)
    }

    /// Create a new open mutable `IN_ORDER` compute command list.
    ///
    /// Fails with [`L0Error::InvalidArgument`] if the active driver does not expose mutable
    /// command lists (`XeDirect` always supports mutable graphs).
    pub fn new_mutable_in_order(ctx: &L0Context) -> L0Result<Self> {
        let caps = ctx.graph_capabilities()?;
        if !caps.supports_mutable_command_list_exp() {
            return Err(L0Error::InvalidArgument(
                "driver does not support ZE_experimental_mutable_command_list".into(),
            ));
        }
        Self::create(ctx, ctx.queue_ordinals().compute, true)
    }

    fn create(ctx: &L0Context, ordinal: u32, mutable: bool) -> L0Result<Self> {
        let imp = match ctx.xe() {
            Some(xe) => GraphImpl::Xe(XeGraph::new(
                xe.device().info().gen,
                xe.instruction_base_va(),
                xe.private_scratch_va(),
            )),
            None => GraphImpl::Ze(ze_create_graph(ctx, ordinal, mutable)?),
        };
        Ok(Self {
            ctx: ctx.clone(),
            imp,
            ordinal,
            state: GraphState::Open,
            mutable,
            launch_count: 0,
            command_count: 0,
            arena_bindings: GraphArenaBindings::new(),
        })
    }

    /// Current lifecycle state ([`GraphState::Open`] or [`GraphState::Closed`]).
    #[inline]
    #[must_use]
    pub const fn state(&self) -> GraphState {
        self.state
    }

    /// Returns `true` when closed and ready for replay.
    #[inline]
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        matches!(self.state, GraphState::Closed)
    }

    /// Returns `true` if this graph supports mutable kernel argument updates.
    #[inline]
    #[must_use]
    pub const fn is_mutable(&self) -> bool {
        self.mutable
    }

    /// Returns `true` if the active driver supports replaying this graph onto an [`ImmediateList`].
    #[inline]
    #[must_use]
    pub const fn supports_immediate_replay(&self) -> bool {
        match &self.imp {
            GraphImpl::Xe(_) => true,
            GraphImpl::Ze(ze) => ze.immediate_append_fn.is_some(),
        }
    }

    /// Hardware compute queue group ordinal backing this command list.
    #[inline]
    #[must_use]
    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Total kernel launches recorded into this graph since creation or last [`Self::reset`].
    #[inline]
    #[must_use]
    pub const fn launch_count(&self) -> usize {
        self.launch_count
    }

    /// Total commands (launches + barriers + copies + fills) recorded into this graph.
    #[inline]
    #[must_use]
    pub const fn command_count(&self) -> usize {
        self.command_count
    }

    /// Returns `true` if no commands have been recorded into this graph.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.command_count == 0
    }

    /// Bind an [`ArenaId`] whose USM virtual addresses were referenced during recording.
    #[inline]
    pub fn bind_arena_id(&mut self, id: ArenaId) {
        self.arena_bindings.bind(id);
    }

    /// Inspect all [`ArenaId`]s bound to this graph.
    #[inline]
    #[must_use]
    pub fn arena_bindings(&self) -> &GraphArenaBindings {
        &self.arena_bindings
    }

    /// Verify all bound [`ArenaId`]s are present in `live_ids` before replaying.
    pub fn verify_arena_ids(&self, live_ids: &[ArenaId]) -> L0Result<()> {
        self.arena_bindings.verify_all_live(live_ids)
    }

    fn ensure_open(&self, op: &str) -> L0Result<()> {
        self.state.ensure_open(op)
    }

    pub(crate) fn ensure_replayable_in(
        &self,
        target_ctx: &L0Context,
        ordinal: u32,
    ) -> L0Result<()> {
        self.state.ensure_closed("replay")?;
        if self.command_count == 0 {
            return Err(L0Error::InvalidArgument(
                "cannot replay an empty CommandListGraph".into(),
            ));
        }
        if !Arc::ptr_eq(&self.ctx.inner, &target_ctx.inner) {
            return Err(L0Error::InvalidArgument(
                "CommandListGraph belongs to a different L0Context than the replay target".into(),
            ));
        }
        if self.ordinal != ordinal {
            return Err(L0Error::InvalidArgument(format!(
                "CommandListGraph ordinal {} does not match replay target ordinal {ordinal}",
                self.ordinal
            )));
        }
        Ok(())
    }

    /// Close this command list (`zeCommandListClose` or `XePrebakedBatch` materialization),
    /// finalizing it for repeated replay.
    pub fn close(&mut self) -> L0Result<()> {
        self.ensure_open("close")?;
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                let ze = self.ctx.ze()?;
                // SAFETY: `ze_graph.handle` is a live open regular command list owned by `self`.
                let rc = unsafe { (ze.lib.ze_command_list_close)(ze_graph.handle) };
                ze_check("zeCommandListClose", rc)?;
            }
            GraphImpl::Xe(xe_graph) => xe_graph.close(&self.ctx)?,
        }
        self.state = GraphState::Closed;
        Ok(())
    }

    /// Reset this command list for re-recording.
    ///
    /// Caller must ensure all prior replays of this graph have completed on the GPU.
    pub fn reset(&mut self) -> L0Result<()> {
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                let ze = self.ctx.ze()?;
                // SAFETY: `ze_graph.handle` is a live regular command list owned by `self`.
                let rc = unsafe { (ze.lib.ze_command_list_reset)(ze_graph.handle) };
                ze_check("zeCommandListReset", rc)?;
            }
            GraphImpl::Xe(xe_graph) => xe_graph.reset(),
        }
        self.state = GraphState::Open;
        self.launch_count = 0;
        self.command_count = 0;
        self.arena_bindings.clear();
        Ok(())
    }

    /// Record an execution/memory barrier into this open graph.
    pub fn barrier(&mut self, signal: Option<&Event>, wait: &[&Event]) -> L0Result<()> {
        self.ensure_open("append barrier")?;
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                append_barrier_raw(&self.ctx, ze_graph.handle, signal, wait)?;
            }
            GraphImpl::Xe(xe_graph) => {
                let (sig, waits) = xe_sync(signal, wait, None)?;
                xe_graph.record_barrier(sig.as_ref(), &waits);
            }
        }
        self.command_count += 1;
        Ok(())
    }

    /// Record a host-to-device copy (`src[0..len]` -> `dst[0..len]`) into this open graph.
    pub fn copy_h2d(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &PinnedHostBuffer,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.record_copy(
            "append copy_h2d",
            "zeCommandListAppendMemoryCopy(graph_H2D)",
            dst.span(),
            src.span(),
            len,
            signal,
            wait,
        )?;
        self.bind_arena_id(dst.arena_id());
        Ok(())
    }

    /// Record a device-to-host copy (`src[0..len]` -> `dst[0..len]`) into this open graph.
    pub fn copy_d2h(
        &mut self,
        dst: &mut PinnedHostBuffer,
        src: &DeviceBuffer,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.record_copy(
            "append copy_d2h",
            "zeCommandListAppendMemoryCopy(graph_D2H)",
            dst.span(),
            src.span(),
            len,
            signal,
            wait,
        )?;
        self.bind_arena_id(src.arena_id());
        Ok(())
    }

    /// Record a device-to-device copy (`src[0..len]` -> `dst[0..len]`) into this open graph.
    pub fn copy_d2d(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.record_copy(
            "append copy_d2d",
            "zeCommandListAppendMemoryCopy(graph_D2D)",
            dst.span(),
            src.span(),
            len,
            signal,
            wait,
        )?;
        self.bind_arena_id(dst.arena_id());
        self.bind_arena_id(src.arena_id());
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal copy recorder shared by H2D/D2H/D2D"
    )]
    fn record_copy(
        &mut self,
        op_name: &str,
        ze_api: &'static str,
        dst: GpuSpan,
        src: GpuSpan,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.ensure_open(op_name)?;
        validate_copy_range(0, 0, len, src.len, dst.len)?;
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                // SAFETY: `validate_copy_range` verified `len` bounds on live distinct buffers.
                unsafe {
                    append_copy_raw(
                        &self.ctx,
                        ze_graph.handle,
                        ze_api,
                        dst.addr as *mut c_void,
                        src.addr as *const c_void,
                        len,
                        signal,
                        wait,
                    )?;
                }
            }
            GraphImpl::Xe(xe_graph) => {
                let (sig, waits) = xe_sync(signal, wait, None)?;
                xe_graph.record_copy(
                    (dst.addr, dst.placement),
                    (src.addr, src.placement),
                    len,
                    sig,
                    waits,
                );
            }
        }
        self.command_count += 1;
        Ok(())
    }

    /// Record an asynchronous zero-fill of `dst[0..dst.len()]` into this open graph.
    pub fn fill_zero(
        &mut self,
        dst: &mut DeviceBuffer,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.ensure_open("append fill_zero")?;
        validate_fill_range(0, dst.len(), dst.len())?;
        let dst_addr = dst.device_addr();
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                // SAFETY: `validate_fill_range` verified `dst.len() > 0` inside live `dst`.
                unsafe {
                    append_fill_zero_raw(
                        &self.ctx,
                        ze_graph.handle,
                        dst_addr as *mut c_void,
                        dst.len(),
                        signal,
                        wait,
                    )?;
                }
            }
            GraphImpl::Xe(xe_graph) => {
                let (sig, waits) = xe_sync(signal, wait, None)?;
                xe_graph.record_fill_zero(dst_addr, dst.len(), sig, waits)?;
            }
        }
        self.bind_arena_id(dst.arena_id());
        self.command_count += 1;
        Ok(())
    }

    /// Replay this closed graph on a regular [`CommandQueue`].
    pub fn replay_on_queue(&self, queue: &mut CommandQueue) -> L0Result<()> {
        queue.execute(self)
    }

    fn submit_on_queue(&self, ctx: &L0Context, queue: &mut QueueImpl) -> L0Result<()> {
        match (queue, &self.imp) {
            (QueueImpl::Ze(q), GraphImpl::Ze(ze_graph)) => {
                let ze = ctx.ze()?;
                let mut raw = ze_graph.handle;
                // SAFETY: `q` is a live queue and `raw` is a closed regular command list in the same context/ordinal.
                let rc = unsafe {
                    (ze.lib.ze_command_queue_execute_command_lists)(
                        *q,
                        1,
                        &raw mut raw,
                        ptr::null_mut(),
                    )
                };
                ze_check("zeCommandQueueExecuteCommandLists", rc)
            }
            (QueueImpl::Xe(stream), GraphImpl::Xe(xe_graph)) => {
                let stream = stream.get_mut();
                xe_graph.replay_on_stream(stream, None, &[])?;
                stream.flush()
            }
            _ => Err(xe_only("cross-backend graph execution")),
        }
    }

    /// Replay this closed graph on an [`ImmediateList`].
    ///
    /// Supports optional replay-time `signal` and `wait` [`Event`]s without baking event resets
    /// into the recorded command list.
    pub fn replay_on_immediate(
        &self,
        list: &mut ImmediateList,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.state.ensure_closed("replay")?;
        if self.command_count == 0 {
            return Err(L0Error::InvalidArgument(
                "cannot replay an empty CommandListGraph".into(),
            ));
        }
        match &self.imp {
            GraphImpl::Ze(ze_graph) => {
                let append_fn = ze_graph.immediate_append_fn.ok_or_else(|| {
                    L0Error::InvalidArgument(
                        "driver does not support zeCommandListImmediateAppendCommandListsExp"
                            .into(),
                    )
                })?;
                // SAFETY: `ze_graph.handle` is a live closed regular command list created in
                // `self.ctx` on `self.ordinal`, and `append_fn` was resolved from L0.
                unsafe {
                    list.append_closed_command_list_exp(
                        &self.ctx,
                        self.ordinal,
                        ze_graph.handle,
                        self.launch_count as u64,
                        append_fn,
                        signal,
                        wait,
                    )
                }
            }
            GraphImpl::Xe(xe_graph) => list.replay_xe_graph(
                &self.ctx,
                self.ordinal,
                self.launch_count as u64,
                signal,
                wait,
                |stream, sig, waits| xe_graph.replay_on_stream(stream, sig, waits),
            ),
        }
    }

    /// Reserve a mutable command ID for the immediately following kernel launch in an open
    /// mutable graph.
    pub fn next_mutable_arg_command_id(&mut self) -> L0Result<u64> {
        self.ensure_open("get next mutable command id")?;
        if !self.mutable {
            return Err(L0Error::InvalidArgument(
                "CommandListGraph was not created with mutable kernel arguments enabled".into(),
            ));
        }
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                let get_id_fn = ze_graph.next_cmd_id_fn.ok_or_else(|| {
                    L0Error::InvalidArgument(
                        "CommandListGraph was not created with ZE_experimental_mutable_command_list"
                            .into(),
                    )
                })?;
                let desc = ze_mutable_command_id_exp_desc_t {
                    stype: ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC,
                    p_next: ptr::null(),
                    flags: ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS,
                };
                let mut cmd_id: u64 = 0;
                // SAFETY: `ze_graph.handle` is a live open mutable command list and `desc`/`cmd_id` are valid.
                let rc = unsafe { get_id_fn(ze_graph.handle, &raw const desc, &raw mut cmd_id) };
                ze_check("zeCommandListGetNextCommandIdExp", rc)?;
                Ok(cmd_id)
            }
            GraphImpl::Xe(xe_graph) => Ok(xe_graph.reserve_cmd_id()),
        }
    }

    /// Patch one or more kernel arguments in a closed mutable graph via direct WC writes
    /// (`XeDirect`) or `zeCommandListUpdateMutableCommandsExp` + `zeCommandListClose` (`LevelZero`).
    ///
    /// Caller must synchronize all prior executions of this graph before calling this method.
    pub fn update_mutable_kernel_args(
        &mut self,
        updates: &[MutableKernelArgUpdate<'_>],
    ) -> L0Result<()> {
        self.state.ensure_closed("update_mutable_kernel_args")?;
        if !self.mutable {
            return Err(L0Error::InvalidArgument(
                "CommandListGraph was not created with mutable kernel arguments enabled".into(),
            ));
        }
        validate_mutable_updates(updates)?;
        if updates.is_empty() {
            return Ok(());
        }
        match &mut self.imp {
            GraphImpl::Xe(xe_graph) => xe_graph.update_mutable_args(updates),
            GraphImpl::Ze(ze_graph) => ze_update_mutable_args(&self.ctx, ze_graph, updates),
        }
    }
}

fn ze_create_graph(ctx: &L0Context, ordinal: u32, mutable: bool) -> L0Result<ZeGraph> {
    let ze = ctx.ze()?;
    let mut_desc = ze_mutable_command_list_exp_desc_t {
        stype: ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC,
        p_next: ptr::null(),
        flags: 0,
    };
    let desc = ze_command_list_desc_t {
        stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
        p_next: if mutable {
            (&raw const mut_desc).cast::<c_void>()
        } else {
            ptr::null()
        },
        command_queue_group_ordinal: ordinal,
        flags: ZE_COMMAND_LIST_FLAG_IN_ORDER,
    };
    let mut handle: ze_command_list_handle_t = ptr::null_mut();
    // SAFETY: `ze.context` and `ze.device` are live handles; `desc` (and chained `mut_desc` when `mutable`) live for the call.
    let rc = unsafe {
        (ze.lib.ze_command_list_create)(ze.context, ze.device, &raw const desc, &raw mut handle)
    };
    ze_check("zeCommandListCreate", rc)?;

    let caps = ctx.graph_capabilities()?;
    let immediate_append_fn = if caps.supports_immediate_append_exp() {
        // SAFETY: `PfnZeCommandListImmediateAppendCommandListsExp` matches upstream `ze_api.h`.
        unsafe {
            ctx.resolve_extension_fn::<PfnZeCommandListImmediateAppendCommandListsExp>(
                c"zeCommandListImmediateAppendCommandListsExp",
            )
        }
    } else {
        None
    };
    let next_cmd_id_fn = if mutable {
        // SAFETY: `PfnZeCommandListGetNextCommandIdExp` matches upstream `ze_api.h`.
        unsafe {
            ctx.resolve_extension_fn::<PfnZeCommandListGetNextCommandIdExp>(
                c"zeCommandListGetNextCommandIdExp",
            )
        }
    } else {
        None
    };
    let update_mutable_fn = if mutable {
        // SAFETY: `PfnZeCommandListUpdateMutableCommandsExp` matches upstream `ze_api.h`.
        unsafe {
            ctx.resolve_extension_fn::<PfnZeCommandListUpdateMutableCommandsExp>(
                c"zeCommandListUpdateMutableCommandsExp",
            )
        }
    } else {
        None
    };
    Ok(ZeGraph {
        handle,
        immediate_append_fn,
        next_cmd_id_fn,
        update_mutable_fn,
    })
}

fn ze_update_mutable_args(
    ctx: &L0Context,
    ze_graph: &ZeGraph,
    updates: &[MutableKernelArgUpdate<'_>],
) -> L0Result<()> {
    let ze = ctx.ze()?;
    let update_fn = ze_graph.update_mutable_fn.ok_or_else(|| {
        L0Error::InvalidArgument(
            "CommandListGraph was not created with ZE_experimental_mutable_command_list".into(),
        )
    })?;
    let mut arg_descs: Vec<ze_mutable_kernel_argument_exp_desc_t> = updates
        .iter()
        .map(|u| ze_mutable_kernel_argument_exp_desc_t {
            stype: ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC,
            p_next: ptr::null(),
            command_id: u.command_id,
            arg_index: u.arg_index,
            arg_size: u.value_bytes.len(),
            p_arg_value: u.value_bytes.as_ptr().cast::<c_void>(),
        })
        .collect();
    for idx in 0..arg_descs.len().saturating_sub(1) {
        let next_ptr = (&raw const arg_descs[idx + 1]).cast::<c_void>();
        arg_descs[idx].p_next = next_ptr;
    }
    let root_desc = ze_mutable_commands_exp_desc_t {
        stype: ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC,
        p_next: arg_descs.as_ptr().cast::<c_void>(),
        flags: 0,
    };
    // SAFETY: `ze_graph.handle` is a live closed mutable command list; `root_desc`, `arg_descs`,
    // and all `value_bytes` slices stay alive for the duration of the call.
    let rc = unsafe { update_fn(ze_graph.handle, &raw const root_desc) };
    ze_check("zeCommandListUpdateMutableCommandsExp", rc)?;
    // Level Zero spec requires calling `zeCommandListClose` after completing mutable updates.
    // SAFETY: `ze_graph.handle` is live and ready to be re-closed after mutable command update.
    let close_rc = unsafe { (ze.lib.ze_command_list_close)(ze_graph.handle) };
    ze_check("zeCommandListClose(after_mutable_update)", close_rc)?;
    Ok(())
}

impl ComputeSink for CommandListGraph {
    fn reserve_mutable_arg_cmd_id(&mut self) -> L0Result<Option<u64>> {
        if self.mutable {
            self.next_mutable_arg_command_id().map(Some)
        } else {
            Ok(None)
        }
    }

    fn launch_kernel(
        &mut self,
        kernel: &Kernel,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.ensure_open("launch kernel")?;
        validate_launch(QueueKind::Compute, group_count, args)?;
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                append_launch_raw(
                    &self.ctx,
                    ze_graph.handle,
                    kernel,
                    group_size,
                    group_count,
                    args,
                    signal,
                    wait,
                )?;
            }
            GraphImpl::Xe(xe_graph) => {
                let LaunchTarget::Xe(loaded) = kernel.prepare_launch(group_size, args)? else {
                    return Err(xe_only("Level Zero kernel launch"));
                };
                let (sig, waits) = xe_sync(signal, wait, None)?;
                xe_graph.record_launch(
                    loaded,
                    group_size,
                    group_count,
                    args,
                    sig.as_ref(),
                    &waits,
                )?;
            }
        }
        self.launch_count += 1;
        self.command_count += 1;
        Ok(())
    }

    fn copy_d2d_arena(
        &mut self,
        arena: &mut DeviceArena,
        dst: ArenaAlloc,
        dst_offset: usize,
        src: ArenaAlloc,
        src_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.ensure_open("append copy_d2d_arena")?;
        let (dst_addr, src_addr) =
            resolve_arena_d2d_addrs(arena, dst, dst_offset, src, src_offset, len)?;
        let dst_place = arena.slab(dst.slab_idx)?.span().placement;
        let src_place = arena.slab(src.slab_idx)?.span().placement;
        match &mut self.imp {
            GraphImpl::Ze(ze_graph) => {
                // SAFETY: `resolve_arena_d2d_addrs` verified live `DeviceBuffer` slabs, bounds, and
                // non-overlapping `[dst, dst+len)` vs `[src, src+len)` ranges.
                unsafe {
                    append_copy_raw(
                        &self.ctx,
                        ze_graph.handle,
                        "zeCommandListAppendMemoryCopy(graph_D2D_arena)",
                        dst_addr as *mut c_void,
                        src_addr as *const c_void,
                        len,
                        signal,
                        wait,
                    )?;
                }
            }
            GraphImpl::Xe(xe_graph) => {
                let (sig, waits) = xe_sync(signal, wait, None)?;
                xe_graph.record_copy(
                    (dst_addr, dst_place),
                    (src_addr, src_place),
                    len,
                    sig,
                    waits,
                );
            }
        }
        self.bind_arena_id(arena.arena_id());
        self.command_count += 1;
        Ok(())
    }
}

impl Drop for CommandListGraph {
    fn drop(&mut self) {
        if let (GraphImpl::Ze(ze_graph), Ok(ze)) = (&self.imp, self.ctx.ze()) {
            // SAFETY: `ze_graph.handle` is a live regular command list exclusively owned by `self`.
            unsafe {
                let _ = (ze.lib.ze_command_list_destroy)(ze_graph.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{DriverExtension, DriverGraphCaps};

    #[test]
    fn arena_bindings_deduplicate_and_detect_reset_generation_rotation() {
        let mut arena_a = DeviceArena::new();
        let arena_b = DeviceArena::new();
        let id_a0 = arena_a.arena_id();
        let id_b0 = arena_b.arena_id();

        let mut bindings = GraphArenaBindings::new();
        bindings.bind(id_a0);
        bindings.bind(id_a0);
        bindings.bind(id_b0);
        assert_eq!(bindings.bound_ids(), &[id_a0, id_b0]);
        assert!(bindings.verify_all_live(&[id_a0, id_b0]).is_ok());

        arena_a.reset().expect("reset arena_a");
        let id_a1 = arena_a.arena_id();
        assert_ne!(id_a0, id_a1);
        assert!(bindings.verify_all_live(&[id_a1, id_b0]).is_err());

        bindings.clear();
        assert_eq!(bindings.bound_ids(), []);
        assert!(bindings.verify_all_live(&[]).is_ok());
    }

    #[test]
    fn driver_graph_caps_require_both_extension_and_resolved_entry_points() {
        let ext = DriverExtension {
            name: "ZE_experimental_mutable_command_list".into(),
            version: (1 << 16) | 1,
        };
        assert_eq!((ext.major(), ext.minor()), (1, 1));

        let advertised_only = DriverGraphCaps {
            immediate_append_exp_version: Some(1 << 16),
            mutable_command_list_exp_version: Some((1 << 16) | 1),
            mutable_command_list_ext_version: None,
            has_immediate_append_exp_fn: false,
            has_mutable_cmdlist_exp_fns: false,
        };
        assert!(!advertised_only.supports_immediate_append_exp());
        assert!(!advertised_only.supports_mutable_command_list_exp());

        let ready = DriverGraphCaps {
            has_immediate_append_exp_fn: true,
            has_mutable_cmdlist_exp_fns: true,
            ..advertised_only
        };
        assert!(ready.supports_immediate_append_exp());
        assert!(ready.supports_mutable_command_list_exp());
    }

    #[test]
    fn graph_state_and_mutable_update_validation_enforce_lifecycle_invariants() {
        assert!(GraphState::Open.ensure_open("launch").is_ok());
        assert!(GraphState::Closed.ensure_open("launch").is_err());
        assert!(GraphState::Closed.ensure_closed("replay").is_ok());
        assert!(GraphState::Open.ensure_closed("replay").is_err());

        let ptr_bytes = 0x1000_u64.to_le_bytes();
        let valid = [MutableKernelArgUpdate {
            command_id: 7,
            arg_index: 2,
            value_bytes: &ptr_bytes,
        }];
        assert!(validate_mutable_updates(&valid).is_ok());

        let empty = [MutableKernelArgUpdate {
            command_id: 7,
            arg_index: 2,
            value_bytes: &[],
        }];
        assert!(validate_mutable_updates(&empty).is_err());
    }
}
