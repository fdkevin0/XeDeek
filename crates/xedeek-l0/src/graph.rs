//! Regular `IN_ORDER` Level Zero command-list graph recording and replay primitives.
//!
//! Records a sequence of ESIMD kernel launches, barriers, and DMA copies once into a closed
//! `ZE_COMMAND_LIST_FLAG_IN_ORDER` command list (`zeCommandListCreate` -> `zeCommandListClose`)
//! and replays the entire command buffer in a single submission via either:
//! - [`CommandListGraph::replay_on_immediate`] (`zeCommandListImmediateAppendCommandListsExp`,
//!   reusing the low-latency ULLS immediate command list + bounded-spin [`Event`] path), or
//! - [`CommandQueue::execute`] (`zeCommandQueueExecuteCommandLists` on an `IN_ORDER` queue).
//!
//! Recorded graphs track [`ArenaId`] generations of all bound arenas/buffers so stale pointers
//! after [`crate::DeviceArena::reset`] are rejected before replay.

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::catalog::ComputeSink;
use crate::cmdlist::{
    append_barrier_raw, append_copy_raw, append_fill_zero_raw, append_launch_raw,
    record_list_submit, resolve_arena_d2d_addrs, validate_copy_range, validate_fill_range,
    ImmediateList, QueueKind,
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
use crate::memory::{ArenaAlloc, DeviceArena, DeviceBuffer, PinnedHostBuffer};
use crate::module::{GroupCount, GroupSize, Kernel, LaunchArgs};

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

/// Safe RAII wrapper over an in-order asynchronous Level Zero regular command queue.
///
/// Executes closed regular [`CommandListGraph`] instances via
/// `zeCommandQueueExecuteCommandLists` and synchronizes via `zeCommandQueueSynchronize`.
pub struct CommandQueue {
    ctx: L0Context,
    handle: ze_command_queue_handle_t,
    ordinal: u32,
    sync: Arc<ListSync>,
    replays: u64,
}

// SAFETY: Level Zero command queues require external synchronization for concurrent submissions;
// `&mut self` on `execute` enforces single-writer access at compile time.
unsafe impl Send for CommandQueue {}

impl fmt::Debug for CommandQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandQueue")
            .field("handle", &self.handle)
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
        // SAFETY: `ctx.inner.context` and `ctx.inner.device` are live handles; `desc` and `handle` pointers are valid.
        let rc = unsafe {
            (ctx.inner.lib.ze_command_queue_create)(
                ctx.inner.context,
                ctx.inner.device,
                &raw const desc,
                &raw mut handle,
            )
        };
        ze_check("zeCommandQueueCreate", rc)?;
        Ok(Self {
            ctx: ctx.clone(),
            handle,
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
        let mut raw = graph.handle;
        // SAFETY: `self.handle` is a live queue and `raw` is a closed regular command list in the same context/ordinal.
        let rc = unsafe {
            (self.ctx.inner.lib.ze_command_queue_execute_command_lists)(
                self.handle,
                1,
                &raw mut raw,
                ptr::null_mut(),
            )
        };
        ze_check("zeCommandQueueExecuteCommandLists", rc)?;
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
        // SAFETY: `self.handle` is a live command queue owned by `self`.
        let rc =
            unsafe { (self.ctx.inner.lib.ze_command_queue_synchronize)(self.handle, u64::MAX) };
        ze_check("zeCommandQueueSynchronize", rc)?;
        self.sync.mark_all_completed();
        Ok(())
    }
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is live and exclusively owned by `self`; drain before destroying.
            unsafe {
                let _ = (self.ctx.inner.lib.ze_command_queue_synchronize)(self.handle, u64::MAX);
                let _ = (self.ctx.inner.lib.ze_command_queue_destroy)(self.handle);
            }
            self.sync.mark_all_completed();
        }
    }
}

/// Safe RAII wrapper over a recordable, replayable `IN_ORDER` Level Zero regular command list.
///
/// Implements [`ComputeSink`] while in [`GraphState::Open`] so existing `xedeek-l0` kernel
/// facades (`W4a16Kernels`, `MiscKernels`, `AttnKernels`, `MoeKernels`, etc.) can record
/// directly into a graph with zero kernel-launcher duplication.
pub struct CommandListGraph {
    ctx: L0Context,
    handle: ze_command_list_handle_t,
    ordinal: u32,
    state: GraphState,
    mutable: bool,
    immediate_append_fn: Option<PfnZeCommandListImmediateAppendCommandListsExp>,
    next_cmd_id_fn: Option<PfnZeCommandListGetNextCommandIdExp>,
    update_mutable_fn: Option<PfnZeCommandListUpdateMutableCommandsExp>,
    launch_count: usize,
    command_count: usize,
    arena_bindings: GraphArenaBindings,
}

// SAFETY: Level Zero command lists require external synchronization for concurrent appends/updates;
// `&mut self` on recording/mutation methods enforces single-writer access at compile time.
unsafe impl Send for CommandListGraph {}

impl fmt::Debug for CommandListGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandListGraph")
            .field("handle", &self.handle)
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

    /// Create a new open mutable `IN_ORDER` compute command list using
    /// `ZE_experimental_mutable_command_list`.
    ///
    /// Fails with [`L0Error::InvalidArgument`] if the active driver does not expose the
    /// mutable command list extension and its entry points.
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
        // SAFETY: `ctx.inner.context` and `ctx.inner.device` are live handles; `desc` (and chained `mut_desc` when `mutable`) live for the call.
        let rc = unsafe {
            (ctx.inner.lib.ze_command_list_create)(
                ctx.inner.context,
                ctx.inner.device,
                &raw const desc,
                &raw mut handle,
            )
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

        Ok(Self {
            ctx: ctx.clone(),
            handle,
            ordinal,
            state: GraphState::Open,
            mutable,
            immediate_append_fn,
            next_cmd_id_fn,
            update_mutable_fn,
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

    /// Returns `true` if this graph was created with `ZE_experimental_mutable_command_list`.
    #[inline]
    #[must_use]
    pub const fn is_mutable(&self) -> bool {
        self.mutable
    }

    /// Returns `true` if the active driver supports replaying this graph onto an [`ImmediateList`].
    #[inline]
    #[must_use]
    pub const fn supports_immediate_replay(&self) -> bool {
        self.immediate_append_fn.is_some()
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

    /// Close this command list (`zeCommandListClose`), finalizing it for repeated replay.
    pub fn close(&mut self) -> L0Result<()> {
        self.ensure_open("close")?;
        // SAFETY: `self.handle` is a live open regular command list owned by `self`.
        let rc = unsafe { (self.ctx.inner.lib.ze_command_list_close)(self.handle) };
        ze_check("zeCommandListClose", rc)?;
        self.state = GraphState::Closed;
        Ok(())
    }

    /// Reset this command list (`zeCommandListReset`) for re-recording.
    ///
    /// Caller must ensure all prior replays of this graph have completed on the GPU.
    pub fn reset(&mut self) -> L0Result<()> {
        // SAFETY: `self.handle` is a live regular command list owned by `self`.
        let rc = unsafe { (self.ctx.inner.lib.ze_command_list_reset)(self.handle) };
        ze_check("zeCommandListReset", rc)?;
        self.state = GraphState::Open;
        self.launch_count = 0;
        self.command_count = 0;
        self.arena_bindings.clear();
        Ok(())
    }

    /// Record an execution/memory barrier into this open graph.
    pub fn barrier(&mut self, signal: Option<&Event>, wait: &[&Event]) -> L0Result<()> {
        self.ensure_open("append barrier")?;
        append_barrier_raw(&self.ctx, self.handle, signal, wait)?;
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
        self.ensure_open("append copy_h2d")?;
        validate_copy_range(0, 0, len, src.len(), dst.len())?;
        // SAFETY: `validate_copy_range` verified `len` bounds on live distinct host/device buffers.
        unsafe {
            append_copy_raw(
                &self.ctx,
                self.handle,
                "zeCommandListAppendMemoryCopy(graph_H2D)",
                dst.as_mut_ptr(),
                src.as_void_ptr(),
                len,
                signal,
                wait,
            )?;
        }
        self.bind_arena_id(dst.arena_id());
        self.command_count += 1;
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
        self.ensure_open("append copy_d2h")?;
        validate_copy_range(0, 0, len, src.len(), dst.len())?;
        // SAFETY: `validate_copy_range` verified `len` bounds on live distinct device/host buffers.
        unsafe {
            append_copy_raw(
                &self.ctx,
                self.handle,
                "zeCommandListAppendMemoryCopy(graph_D2H)",
                dst.as_mut_void_ptr(),
                src.as_ptr(),
                len,
                signal,
                wait,
            )?;
        }
        self.bind_arena_id(src.arena_id());
        self.command_count += 1;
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
        self.ensure_open("append copy_d2d")?;
        validate_copy_range(0, 0, len, src.len(), dst.len())?;
        // SAFETY: `validate_copy_range` verified `len` bounds; distinct `&mut`/`&` borrows prevent aliasing.
        unsafe {
            append_copy_raw(
                &self.ctx,
                self.handle,
                "zeCommandListAppendMemoryCopy(graph_D2D)",
                dst.as_mut_ptr(),
                src.as_ptr(),
                len,
                signal,
                wait,
            )?;
        }
        self.bind_arena_id(dst.arena_id());
        self.bind_arena_id(src.arena_id());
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
        // SAFETY: `validate_fill_range` verified `dst.len() > 0` inside live `dst`.
        unsafe {
            append_fill_zero_raw(
                &self.ctx,
                self.handle,
                dst.as_mut_ptr(),
                dst.len(),
                signal,
                wait,
            )?;
        }
        self.bind_arena_id(dst.arena_id());
        self.command_count += 1;
        Ok(())
    }

    /// Replay this closed graph on a regular [`CommandQueue`] via `zeCommandQueueExecuteCommandLists`.
    pub fn replay_on_queue(&self, queue: &mut CommandQueue) -> L0Result<()> {
        queue.execute(self)
    }

    /// Replay this closed graph on an [`ImmediateList`] via
    /// `zeCommandListImmediateAppendCommandListsExp`.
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
        let append_fn = self.immediate_append_fn.ok_or_else(|| {
            L0Error::InvalidArgument(
                "driver does not support zeCommandListImmediateAppendCommandListsExp".into(),
            )
        })?;
        // SAFETY: `self.handle` is a live closed regular command list created in `self.ctx` on
        // `self.ordinal`, and `append_fn` was resolved from `zeCommandListImmediateAppendCommandListsExp`.
        unsafe {
            list.append_closed_command_list_exp(
                &self.ctx,
                self.ordinal,
                self.handle,
                self.launch_count as u64,
                append_fn,
                signal,
                wait,
            )
        }
    }

    /// Reserve a mutable command ID for the immediately following kernel launch in an open
    /// mutable graph (`zeCommandListGetNextCommandIdExp` with `KERNEL_ARGUMENTS`).
    pub fn next_mutable_arg_command_id(&mut self) -> L0Result<u64> {
        self.ensure_open("get next mutable command id")?;
        let get_id_fn = self.next_cmd_id_fn.ok_or_else(|| {
            L0Error::InvalidArgument(
                "CommandListGraph was not created with ZE_experimental_mutable_command_list".into(),
            )
        })?;
        let desc = ze_mutable_command_id_exp_desc_t {
            stype: ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC,
            p_next: ptr::null(),
            flags: ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS,
        };
        let mut cmd_id: u64 = 0;
        // SAFETY: `self.handle` is a live open mutable command list and `desc`/`cmd_id` are valid.
        let rc = unsafe { get_id_fn(self.handle, &raw const desc, &raw mut cmd_id) };
        ze_check("zeCommandListGetNextCommandIdExp", rc)?;
        Ok(cmd_id)
    }

    /// Patch one or more kernel arguments in a closed mutable graph via
    /// `zeCommandListUpdateMutableCommandsExp`, then re-close (`zeCommandListClose`) per L0 spec.
    ///
    /// Caller must synchronize all prior executions of this graph before calling this method.
    pub fn update_mutable_kernel_args(
        &mut self,
        updates: &[MutableKernelArgUpdate<'_>],
    ) -> L0Result<()> {
        self.state.ensure_closed("update_mutable_kernel_args")?;
        let update_fn = self.update_mutable_fn.ok_or_else(|| {
            L0Error::InvalidArgument(
                "CommandListGraph was not created with ZE_experimental_mutable_command_list".into(),
            )
        })?;
        validate_mutable_updates(updates)?;
        if updates.is_empty() {
            return Ok(());
        }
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
        // SAFETY: `self.handle` is a live closed mutable command list; `root_desc`, `arg_descs`,
        // and all `value_bytes` slices stay alive and pinned on stack/heap for the duration of the call.
        let rc = unsafe { update_fn(self.handle, &raw const root_desc) };
        ze_check("zeCommandListUpdateMutableCommandsExp", rc)?;
        // Level Zero spec requires calling `zeCommandListClose` after completing mutable updates.
        // SAFETY: `self.handle` is live and ready to be re-closed after mutable command update.
        let close_rc = unsafe { (self.ctx.inner.lib.ze_command_list_close)(self.handle) };
        ze_check("zeCommandListClose(after_mutable_update)", close_rc)?;
        Ok(())
    }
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
        append_launch_raw(
            &self.ctx,
            self.handle,
            QueueKind::Compute,
            kernel,
            group_size,
            group_count,
            args,
            signal,
            wait,
        )?;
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
        // SAFETY: `resolve_arena_d2d_addrs` verified live `DeviceBuffer` slabs, bounds, and
        // non-overlapping `[dst, dst+len)` vs `[src, src+len)` ranges.
        unsafe {
            append_copy_raw(
                &self.ctx,
                self.handle,
                "zeCommandListAppendMemoryCopy(graph_D2D_arena)",
                dst_addr as *mut c_void,
                src_addr as *const c_void,
                len,
                signal,
                wait,
            )?;
        }
        self.bind_arena_id(arena.arena_id());
        self.command_count += 1;
        Ok(())
    }
}

impl Drop for CommandListGraph {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is a live regular command list exclusively owned by `self`.
            unsafe {
                let _ = (self.ctx.inner.lib.ze_command_list_destroy)(self.handle);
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
