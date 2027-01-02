//! Algebraic persistent-state descriptor IR (`StateLayout`) and materialized [`StateArena`].
//!
//! Classifies every model family's KV cache, recurrent state (GDN / GDP / PLE / SConv ring),
//! and ephemeral scratch into three algebraic variants ([`StateKind`]). In-place L1 prefix rewind
//! eligibility, full vs. wrapping-only prefix snapshot extents, and speculative rollback strategy
//! are derived mathematically from the descriptor set rather than model-family branches.

use std::borrow::Cow;

use xedeek_core::arch::{AttnWindow, ModelPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec};
use xedeek_core::MemoryClass;
use xedeek_gpu::{ArenaAlloc, ArenaId, ComputeSink, DeviceArena, L0Context, PinnedHostBuffer};

use crate::causal_target::DevSlice;
use crate::kv::nvme_cache::{copy_dev_slice_d2h_chunked, copy_dev_slice_h2d_chunked, SegmentSrc};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

/// Default SConv4 power-of-two ring slot capacity used by looped `AttnRes` models.
pub const DEFAULT_SCONV_RING_SLOTS: usize = 16;

/// Default paged SWA headroom tokens added above the active sliding window when sizing ring buffers.
const DEFAULT_SWA_RING_HEADROOM_TOKENS: usize = 512;

/// Ring-buffer geometry (`slots` total circular slots, `taps` causal lookback taps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RingGeom {
    /// Total circular buffer capacity in tokens.
    pub slots: usize,
    /// Number of causal lookback positions required at a boundary (`>= 1`).
    pub taps: usize,
}

impl RingGeom {
    /// Returns `true` when all `taps - 1` causal history positions preceding `keep_tokens`
    /// remain un-overwritten in the circular buffer after advancing to `high_water_tokens`.
    #[must_use]
    pub const fn is_intact(self, keep_tokens: usize, high_water_tokens: usize) -> bool {
        if keep_tokens > high_water_tokens || self.slots == 0 {
            return false;
        }
        if keep_tokens == high_water_tokens || high_water_tokens == 0 {
            return true;
        }
        let needed_history = self.taps.saturating_sub(1);
        high_water_tokens
            <= keep_tokens
                .saturating_sub(needed_history)
                .saturating_add(self.slots)
    }
}

/// Speculative verification rollback mechanism for a [`StateKind::RecurrentFixed`] state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RollbackKind {
    /// Speculative verify rollback is not supported for this recurrent state.
    None,
    /// Double-buffered ping-pong swap between primary and shadow state (`flash_next` GDN/PLE).
    PingPong,
    /// Snapshot before verify and replay only the accepted token tail (`compiled` GDN).
    SnapshotReplay,
    /// Async D2D pre-step snapshots per verify position (`nemochonk` GDP).
    PreStepSnapshots,
    /// O(1) cursor rewind inside a power-of-two ring buffer (`inkling` SConv rings).
    RingCursor,
}

/// Algebraic classification of a single state tensor group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateKind {
    /// Append-only (or ring-bounded SWA) paged/linear KV cache.
    AppendOnlyPaged {
        /// Logical tokens per page (`64` for paged KV, `1` for linear MLA/DSA/Inkling KV).
        page_tokens: usize,
        /// Bytes stored per token across this state's sub-tensors.
        bytes_per_tok: usize,
        /// Fixed ring capacity in tokens for sliding-window caches (`None` for full KV).
        ring_cap: Option<usize>,
        /// Active sliding-window attention span in tokens (`None` for full KV).
        window: Option<usize>,
        /// Signed token-length offset relative to trunk prefix length (e.g. `-1` for MTP DSA).
        token_bias: isize,
    },
    /// Fixed-size recurrent state (GDN, GDP, PLE, or SConv ring).
    RecurrentFixed {
        /// Fixed byte length of this recurrent state per slot.
        byte_len: usize,
        /// Optional circular ring geometry when rewinding within ring bounds is exact.
        ring: Option<RingGeom>,
        /// Mechanism used to restore state on rejected speculative tokens.
        rollback: RollbackKind,
    },
    /// Ephemeral scratch/workspace buffer excluded from prefix snapshots (`0 B`).
    SlotEphemeral {
        /// Reserved byte length for transient scratch state.
        byte_len: usize,
    },
}

impl StateKind {
    /// Total bytes reserved per slot for this state under `max_ctx`.
    #[must_use]
    pub const fn reservation_bytes(self, max_ctx: usize) -> usize {
        match self {
            Self::AppendOnlyPaged {
                page_tokens,
                bytes_per_tok,
                ring_cap,
                ..
            } => {
                let cap = match ring_cap {
                    Some(c) => c,
                    None => max_ctx,
                };
                let page = if page_tokens == 0 { 1 } else { page_tokens };
                cap.div_ceil(page)
                    .saturating_mul(page)
                    .saturating_mul(bytes_per_tok)
            }
            Self::RecurrentFixed { byte_len, .. } | Self::SlotEphemeral { byte_len } => byte_len,
        }
    }

    /// Returns `true` when this state can be rewound in place from `high_water_tokens` back to
    /// `keep_tokens` without restoring a host/NVMe snapshot.
    #[must_use]
    pub const fn can_rewind_in_place(self, keep_tokens: usize, high_water_tokens: usize) -> bool {
        if keep_tokens > high_water_tokens {
            return false;
        }
        match self {
            Self::AppendOnlyPaged { ring_cap: None, .. } | Self::SlotEphemeral { .. } => true,
            Self::AppendOnlyPaged {
                ring_cap: Some(cap),
                window,
                ..
            } => {
                let taps = match window {
                    Some(w) => w,
                    None => cap,
                };
                RingGeom { slots: cap, taps }.is_intact(keep_tokens, high_water_tokens)
            }
            Self::RecurrentFixed {
                ring: Some(geom), ..
            } => geom.is_intact(keep_tokens, high_water_tokens),
            Self::RecurrentFixed { ring: None, .. } => false,
        }
    }

    /// Splits `snapshot_byte_len(prefix_len, max_ctx, SnapshotMask::Full)` into
    /// `(immutable_prefix_bytes, mutable_tail_bytes)`.
    ///
    /// `immutable_prefix_bytes` covers only complete, append-only pages that the next decode
    /// token will never mutate (safe for parallel hardware BCS D2H). `mutable_tail_bytes` covers
    /// recurrent states, circular ring buffers, and any partial tail page (`tokens % page != 0`)
    /// that must be D2D-staged on CCS before Token-1 Decode starts.
    #[must_use]
    pub const fn snapshot_immutable_mutable_split(
        self,
        prefix_len: usize,
        max_ctx: usize,
    ) -> (usize, usize) {
        let total = self.snapshot_byte_len(prefix_len, max_ctx, SnapshotMask::Full);
        if total == 0 {
            return (0, 0);
        }
        match self {
            Self::SlotEphemeral { .. } => (0, 0),
            Self::RecurrentFixed { .. }
            | Self::AppendOnlyPaged {
                ring_cap: Some(_), ..
            } => (0, total),
            Self::AppendOnlyPaged {
                page_tokens,
                bytes_per_tok,
                ring_cap: None,
                token_bias,
                ..
            } => {
                let biased = (prefix_len as isize).saturating_add(token_bias);
                if biased <= 0 {
                    return (0, 0);
                }
                let eff_tokens = biased as usize;
                let clamped = if eff_tokens < max_ctx {
                    eff_tokens
                } else {
                    max_ctx
                };
                let page = if page_tokens == 0 { 1 } else { page_tokens };
                let full_bytes = (clamped / page)
                    .saturating_mul(page)
                    .saturating_mul(bytes_per_tok);
                let imm = if full_bytes < total {
                    full_bytes
                } else {
                    total
                };
                (imm, total - imm)
            }
        }
    }

    /// Returns the number of bytes to copy from this state into a prefix snapshot at `prefix_len`.
    #[must_use]
    pub const fn snapshot_byte_len(
        self,
        prefix_len: usize,
        max_ctx: usize,
        mask: SnapshotMask,
    ) -> usize {
        match self {
            Self::SlotEphemeral { .. } => 0,
            Self::RecurrentFixed { byte_len, .. } => {
                if prefix_len == 0 {
                    0
                } else {
                    byte_len
                }
            }
            Self::AppendOnlyPaged {
                page_tokens,
                bytes_per_tok,
                ring_cap,
                token_bias,
                ..
            } => {
                let biased = (prefix_len as isize).saturating_add(token_bias);
                if biased <= 0 {
                    return 0;
                }
                let eff_tokens = biased as usize;
                if let Some(cap) = ring_cap {
                    let page = if page_tokens == 0 { 1 } else { page_tokens };
                    cap.div_ceil(page)
                        .saturating_mul(page)
                        .saturating_mul(bytes_per_tok)
                } else {
                    if matches!(mask, SnapshotMask::WrappingOnly) {
                        return 0;
                    }
                    let clamped = if eff_tokens < max_ctx {
                        eff_tokens
                    } else {
                        max_ctx
                    };
                    let page = if page_tokens == 0 { 1 } else { page_tokens };
                    clamped
                        .div_ceil(page)
                        .saturating_mul(page)
                        .saturating_mul(bytes_per_tok)
                }
            }
        }
    }
}

/// Filter controlling which persistent states are included in prefix snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SnapshotMask {
    /// Capture all persistent KV and recurrent state (excluding `SlotEphemeral`).
    Full,
    /// Capture only wrapping rings and fixed recurrent states, leaving unbounded full KV in VRAM.
    WrappingOnly,
}

/// Per-slot speculative drafting strategy attached to a [`StateArena`] / scheduler slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftPolicy {
    /// Standard single-token autoregressive decode (`k = 1`).
    #[default]
    None,
    /// Zero-VRAM prompt-lookup n-gram drafting (`k = 1 + draft_k`).
    PromptLookup {
        /// Maximum candidate draft tokens proposed per verification burst (`1..=7`).
        max_draft_k: usize,
    },
    /// Neural speculative drafter (`MTP` / `DFlash2` / `EAGLE-3`) proposing up to `max_draft_k`.
    Neural {
        /// Maximum candidate draft tokens proposed per verification burst (`1..=7`).
        max_draft_k: usize,
    },
}

impl DraftPolicy {
    /// Maximum candidate draft tokens proposed per verify step (`0` when disabled).
    #[must_use]
    pub const fn max_draft_k(self) -> usize {
        match self {
            Self::None => 0,
            Self::PromptLookup { max_draft_k } | Self::Neural { max_draft_k } => max_draft_k,
        }
    }

    /// Returns `true` when speculative drafting is enabled on this slot.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.max_draft_k() > 0
    }
}

/// Model-wide speculative verification rollback plan derived algebraically from all descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecRollbackPlan {
    /// No recurrent states exist; truncating append-only KV cursors is exact.
    TruncateOnly,
    /// All recurrent states are ring-buffered (`RingCursor`); O(1) cursor rewind is exact.
    RingCursorRewind,
    /// Recurrent states use double-buffered ping-pong swaps (`PingPong`).
    PingPongSwap,
    /// Recurrent states snapshot before verify and replay accepted tokens (`SnapshotReplay`).
    SnapshotAndReplay,
    /// Recurrent states capture async per-step pre-step snapshots (`PreStepSnapshots`).
    PreStepSnapshots,
    /// At least one recurrent state declares `RollbackKind::None`.
    Unsupported,
}

/// Declarative description of one state allocation in [`StateLayout`] / [`StateArena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateDescriptor {
    /// Stable identifier (e.g. `"kv.v0"`, `"gdn.v1"`, `"mtp.dsa"`, `"workspace"`).
    pub id: Cow<'static, str>,
    /// Algebraic state kind governing rewind, snapshotting, and speculative rollback.
    pub kind: StateKind,
    /// `true` when allocated independently per active batch slot (`0..max_slots`).
    pub per_slot: bool,
    /// Logical visit index associated with this descriptor (`None` for global/shared buffers).
    pub visit_idx: Option<usize>,
    /// Reserved byte size per slot (or single shared allocation when `!per_slot`).
    pub reserved_bytes_per_slot: usize,
}

/// One contiguous device slice and byte extent to copy during a prefix snapshot or restore.
#[derive(Debug, Clone, Copy)]
pub struct SnapshotSegment {
    /// Index of the originating [`StateDescriptor`] in [`StateLayout::descriptors`].
    pub descriptor_idx: usize,
    /// Materialized device slice (`DevSlice::null()` when queried from an offline [`StateLayout`]).
    pub slice: DevSlice,
    /// Byte length to transfer from the start of `slice` (`> 0`).
    pub byte_len: usize,
    /// Algebraic kind of the originating descriptor.
    pub kind: StateKind,
}

/// Offline descriptor-only state layout usable without a Level Zero device or materialized into
/// a [`StateArena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateLayout {
    max_ctx: usize,
    max_slots: usize,
    descriptors: Vec<StateDescriptor>,
}

impl StateLayout {
    /// Creates an empty [`StateLayout`] for `max_ctx` context tokens and `max_slots` batch slots.
    pub fn new(max_ctx: usize, max_slots: usize) -> Result<Self, EngineError> {
        if max_ctx == 0 || max_slots == 0 {
            return Err(EngineError::InvalidKvPlan(
                "StateLayout requires positive max_ctx and max_slots",
            ));
        }
        Ok(Self {
            max_ctx,
            max_slots,
            descriptors: Vec::new(),
        })
    }

    /// Derives the complete algebraic [`StateLayout`] directly from a declarative [`ModelPlan`].
    pub fn from_model_plan(
        plan: &ModelPlan,
        max_ctx: usize,
        max_slots: usize,
    ) -> Result<Self, EngineError> {
        plan.validate()?;
        let mut layout = Self::new(max_ctx, max_slots)?;
        let visits = expand_schedule_visits(plan);
        let is_wide_res = matches!(plan.residual, ResidualSpec::WideResidual { .. });
        let is_dhc = matches!(plan.residual, ResidualSpec::DynamicHc { .. });
        let is_looped = matches!(plan.schedule, ScheduleSpec::Looped { .. });

        for (visit_idx, phys_l) in visits.into_iter().enumerate() {
            let layer = &plan.layers[phys_l];
            push_mixer_descriptors(
                &mut layout,
                visit_idx,
                &layer.token_mixer,
                (is_wide_res, is_dhc, is_looped),
            );
            if plan.sconv_taps > 0 {
                let sconv_bytes = sconv_ring_bytes(plan, &layer.token_mixer);
                layout.push(
                    format!("sconv.v{visit_idx}"),
                    StateKind::RecurrentFixed {
                        byte_len: sconv_bytes,
                        ring: Some(RingGeom {
                            slots: DEFAULT_SCONV_RING_SLOTS,
                            taps: plan.sconv_taps as usize,
                        }),
                        rollback: RollbackKind::RingCursor,
                    },
                    true,
                    Some(visit_idx),
                );
            }
        }

        for &ple_l in &plan.ple_layers {
            let ple_bytes = (plan.dims.hidden_size as usize) * 4 * 2;
            layout.push(
                format!("ple.l{ple_l}"),
                StateKind::RecurrentFixed {
                    byte_len: ple_bytes,
                    ring: None,
                    rollback: if is_dhc {
                        RollbackKind::PingPong
                    } else {
                        RollbackKind::SnapshotReplay
                    },
                },
                true,
                Some(ple_l as usize),
            );
        }

        if plan.mtp.depth > 0 && is_wide_res {
            layout.push(
                "mtp.dsa",
                StateKind::AppendOnlyPaged {
                    page_tokens: 1,
                    bytes_per_tok: dsa_bytes_per_tok(256, 128),
                    ring_cap: None,
                    window: None,
                    token_bias: -1,
                },
                true,
                None,
            );
        }

        // Reserve a shared ephemeral workspace descriptor so snapshots always verify 0-B exclusion.
        let ws_bytes = (plan.dims.hidden_size as usize) * 2 * 4;
        layout.push(
            "workspace.ephemeral",
            StateKind::SlotEphemeral { byte_len: ws_bytes },
            false,
            None,
        );

        Ok(layout)
    }

    /// Appends a [`StateDescriptor`] and returns its descriptor index.
    pub fn push(
        &mut self,
        id: impl Into<Cow<'static, str>>,
        kind: StateKind,
        per_slot: bool,
        visit_idx: Option<usize>,
    ) -> usize {
        let idx = self.descriptors.len();
        let reserved_bytes_per_slot = kind.reservation_bytes(self.max_ctx);
        self.descriptors.push(StateDescriptor {
            id: id.into(),
            kind,
            per_slot,
            visit_idx,
            reserved_bytes_per_slot,
        });
        idx
    }

    /// Configured maximum context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Configured maximum concurrent batch slot count.
    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// All registered state descriptors in deterministic reservation order.
    #[must_use]
    pub fn descriptors(&self) -> &[StateDescriptor] {
        &self.descriptors
    }

    /// Total logical byte footprint across all descriptors and slots (excluding arena alignment).
    #[must_use]
    pub fn total_reserved_bytes(&self) -> usize {
        self.descriptors.iter().fold(0usize, |acc, d| {
            let mult = if d.per_slot { self.max_slots } else { 1 };
            acc.saturating_add(d.reserved_bytes_per_slot.saturating_mul(mult))
        })
    }

    /// Returns `true` iff every descriptor in the layout supports exact in-place rewind from
    /// `high_water_tokens` back to `keep_tokens`.
    #[must_use]
    pub fn can_rewind_in_place(&self, keep_tokens: usize, high_water_tokens: usize) -> bool {
        if keep_tokens > high_water_tokens {
            return false;
        }
        self.descriptors
            .iter()
            .all(|d| d.kind.can_rewind_in_place(keep_tokens, high_water_tokens))
    }

    /// Computes all non-empty snapshot segments for `slot` at `prefix_len` under `mask`.
    ///
    /// On an unmaterialized [`StateLayout`], each segment carries [`DevSlice::null()`].
    #[must_use]
    pub fn snapshot_segments(
        &self,
        slot: usize,
        prefix_len: usize,
        mask: SnapshotMask,
    ) -> Vec<SnapshotSegment> {
        if slot >= self.max_slots {
            return Vec::new();
        }
        self.collect_snapshot_segments(prefix_len, mask, |_| DevSlice::null())
    }

    /// Sum of `byte_len` across [`Self::snapshot_segments`].
    #[must_use]
    pub fn snapshot_total_bytes(
        &self,
        slot: usize,
        prefix_len: usize,
        mask: SnapshotMask,
    ) -> usize {
        self.snapshot_segments(slot, prefix_len, mask)
            .into_iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.byte_len))
    }

    /// Derives the speculative verification rollback plan across all registered descriptors.
    #[must_use]
    pub fn speculative_rollback_plan(&self) -> SpecRollbackPlan {
        let mut saw_recurrent = false;
        let mut has_pre_step = false;
        let mut has_snap_replay = false;
        let mut has_ping_pong = false;
        for d in &self.descriptors {
            if let StateKind::RecurrentFixed { rollback, .. } = d.kind {
                saw_recurrent = true;
                match rollback {
                    RollbackKind::None => return SpecRollbackPlan::Unsupported,
                    RollbackKind::PreStepSnapshots => has_pre_step = true,
                    RollbackKind::SnapshotReplay => has_snap_replay = true,
                    RollbackKind::PingPong => has_ping_pong = true,
                    RollbackKind::RingCursor => {}
                }
            }
        }
        if !saw_recurrent {
            SpecRollbackPlan::TruncateOnly
        } else if has_pre_step {
            SpecRollbackPlan::PreStepSnapshots
        } else if has_snap_replay {
            SpecRollbackPlan::SnapshotAndReplay
        } else if has_ping_pong {
            SpecRollbackPlan::PingPongSwap
        } else {
            SpecRollbackPlan::RingCursorRewind
        }
    }

    /// Returns `true` when speculative verification must capture pre-step/pre-verify snapshots
    /// of recurrent state before advancing the target.
    #[must_use]
    pub fn requires_pre_step_snapshot(&self) -> bool {
        matches!(
            self.speculative_rollback_plan(),
            SpecRollbackPlan::PreStepSnapshots | SpecRollbackPlan::SnapshotAndReplay
        )
    }

    /// Materializes every descriptor into one contiguous Level Zero [`DeviceArena`].
    pub fn materialize(&self, ctx: &L0Context) -> Result<StateArena, EngineError> {
        let (mut arena, allocs) = self.reserve_into_arena(DeviceArena::for_device_with_class(
            ctx,
            MemoryClass::L3ResidentState,
        ))?;
        arena.materialize(ctx)?;
        resolve_state_arena(self.clone(), arena, allocs)
    }

    /// Offline materialization backed by synthetic virtual addresses starting at `base_addr`,
    /// compatible with [`xedeek_gpu::RecordingComputeSink`].
    pub fn materialize_synthetic(&self, base_addr: u64) -> Result<StateArena, EngineError> {
        let (mut arena, allocs) = self.reserve_into_arena(DeviceArena::new())?;
        arena.materialize_synthetic(base_addr)?;
        resolve_state_arena(self.clone(), arena, allocs)
    }

    fn reserve_into_arena(
        &self,
        mut arena: DeviceArena,
    ) -> Result<(DeviceArena, Vec<Vec<ArenaAlloc>>), EngineError> {
        let mut all_allocs = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let n = if d.per_slot { self.max_slots } else { 1 };
            let mut slot_allocs = Vec::with_capacity(n);
            for _ in 0..n {
                let alloc = if d.reserved_bytes_per_slot == 0 {
                    crate::causal_target::ZERO_ALLOC
                } else {
                    arena.reserve(d.reserved_bytes_per_slot)?
                };
                slot_allocs.push(alloc);
            }
            all_allocs.push(slot_allocs);
        }
        Ok((arena, all_allocs))
    }

    fn collect_snapshot_segments(
        &self,
        prefix_len: usize,
        mask: SnapshotMask,
        mut slice_for: impl FnMut(usize) -> DevSlice,
    ) -> Vec<SnapshotSegment> {
        let mut out = Vec::new();
        for (descriptor_idx, d) in self.descriptors.iter().enumerate() {
            let byte_len = d.kind.snapshot_byte_len(prefix_len, self.max_ctx, mask);
            if byte_len > 0 {
                out.push(SnapshotSegment {
                    descriptor_idx,
                    slice: slice_for(descriptor_idx),
                    byte_len,
                    kind: d.kind,
                });
            }
        }
        out
    }
}

/// Materialized [`DeviceArena`] paired with its algebraic [`StateLayout`], per-slot [`DevSlice`]s,
/// and per-slot speculative [`DraftPolicy`] attachments.
pub struct StateArena {
    arena: DeviceArena,
    layout: StateLayout,
    slices: Vec<Vec<DevSlice>>,
    slot_draft_policies: Vec<DraftPolicy>,
}

impl StateArena {
    /// Maximum context length in tokens configured for this arena.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.layout.max_ctx()
    }

    /// Maximum concurrent batch slots configured for this arena.
    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.layout.max_slots()
    }

    /// Returns the attached [`DraftPolicy`] for `slot` (`DraftPolicy::None` if out of bounds).
    #[must_use]
    pub fn slot_draft_policy(&self, slot: usize) -> DraftPolicy {
        self.slot_draft_policies
            .get(slot)
            .copied()
            .unwrap_or(DraftPolicy::None)
    }

    /// Attaches a per-slot speculative [`DraftPolicy`] to `slot`.
    pub fn set_slot_draft_policy(
        &mut self,
        slot: usize,
        policy: DraftPolicy,
    ) -> Result<(), EngineError> {
        let entry = self
            .slot_draft_policies
            .get_mut(slot)
            .ok_or_else(|| EngineError::Runtime(format!("StateArena slot {slot} out of bounds")))?;
        *entry = policy;
        Ok(())
    }

    /// Resets `slot`'s attached speculative policy back to [`DraftPolicy::None`].
    pub fn clear_slot_draft_policy(&mut self, slot: usize) {
        if let Some(entry) = self.slot_draft_policies.get_mut(slot) {
            *entry = DraftPolicy::None;
        }
    }

    /// Returns `true` when `slot` has an active [`DraftPolicy`] and the arena's algebraic
    /// rollback plan supports speculative verification rollback.
    #[must_use]
    pub fn can_speculate_slot(&self, slot: usize) -> bool {
        self.slot_draft_policy(slot).is_enabled()
            && self.speculative_rollback_plan() != SpecRollbackPlan::Unsupported
    }

    /// Number of persistent state descriptors tracked by this arena.
    #[must_use]
    pub fn descriptor_count(&self) -> usize {
        self.layout.descriptors().len()
    }

    pub(crate) fn copy_slice_d2d_to_buf(
        &self,
        sl: DevSlice,
        list: &mut xedeek_gpu::ImmediateList,
        dst: &mut xedeek_gpu::DeviceBuffer,
        (dst_off, len): (usize, usize),
        (sig, wait): (Option<&xedeek_gpu::Event>, &[&xedeek_gpu::Event]),
    ) -> xedeek_gpu::L0Result<()> {
        sl.copy_d2d_to_buf(&self.arena, list, dst, dst_off, len, sig, wait)
    }

    pub(crate) fn copy_slice_d2d_from_buf(
        &mut self,
        sl: DevSlice,
        list: &mut xedeek_gpu::ImmediateList,
        src: &xedeek_gpu::DeviceBuffer,
        src_off: usize,
        len: usize,
    ) -> xedeek_gpu::L0Result<()> {
        sl.copy_d2d_from_buf(&mut self.arena, list, src, src_off, len, None, &[])
    }

    pub(crate) fn copy_slice_d2h(
        &self,
        sl: DevSlice,
        list: &mut xedeek_gpu::ImmediateList,
        stage: &mut PinnedHostBuffer,
        (stage_off, len): (usize, usize),
        (sig, wait): (Option<&xedeek_gpu::Event>, &[&xedeek_gpu::Event]),
    ) -> xedeek_gpu::L0Result<()> {
        sl.copy_d2h(&self.arena, list, stage, stage_off, len, sig, wait)
    }

    pub(crate) fn copy_slice_h2d_chunked(
        &mut self,
        list: &mut xedeek_gpu::ImmediateList,
        sl: DevSlice,
        src: &[u8],
        stage: &mut PinnedHostBuffer,
    ) -> Result<(), EngineError> {
        crate::kv::nvme_cache::copy_dev_slice_h2d_chunked(&mut self.arena, list, sl, src, stage)
    }

    pub(crate) fn fill_slice_zero(
        &mut self,
        sl: DevSlice,
        list: &mut xedeek_gpu::ImmediateList,
        len: usize,
    ) -> xedeek_gpu::L0Result<()> {
        sl.fill_zero(&mut self.arena, list, len)
    }

    /// Total bytes reserved inside the materialized [`DeviceArena`] (including alignment).
    #[must_use]
    pub fn total_reserved_bytes(&self) -> usize {
        self.arena.total_reserved_bytes()
    }

    /// Total bytes actually allocated in the backing [`DeviceArena`].
    #[must_use]
    pub fn total_allocated_bytes(&self) -> usize {
        self.arena.total_allocated_bytes()
    }

    /// Generation-checked [`ArenaId`] of the backing [`DeviceArena`].
    #[must_use]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena.arena_id()
    }

    /// Looks up the materialized [`DevSlice`] for `(descriptor_idx, slot)`.
    #[must_use]
    pub fn slice(&self, descriptor_idx: usize, slot: usize) -> Option<DevSlice> {
        let desc = self.layout.descriptors.get(descriptor_idx)?;
        let idx = if desc.per_slot { slot } else { 0 };
        self.slices.get(descriptor_idx)?.get(idx).copied()
    }

    /// Logical reserved byte length per slot for `descriptor_idx`.
    #[must_use]
    pub(crate) fn slot_reserved_bytes(&self, descriptor_idx: usize) -> Option<usize> {
        Some(
            self.layout
                .descriptors
                .get(descriptor_idx)?
                .reserved_bytes_per_slot,
        )
    }

    /// Builds a [`SegmentSrc`] referencing the leading `len` bytes of `(descriptor_idx, slot)`.
    #[must_use]
    pub(crate) fn segment_src_slot_len(
        &self,
        descriptor_idx: usize,
        slot: usize,
        len: usize,
    ) -> Option<SegmentSrc<'_>> {
        Some(SegmentSrc::ArenaSlice {
            arena: &self.arena,
            slice: self.slice(descriptor_idx, slot)?,
            len,
        })
    }

    /// Uploads raw host bytes into `(descriptor_idx, slot)` via a chunked H2D staging buffer.
    pub(crate) fn copy_plane_slot_h2d(
        &mut self,
        list: &mut xedeek_gpu::ImmediateList,
        stage: &mut PinnedHostBuffer,
        descriptor_idx: usize,
        slot: usize,
        src: &[u8],
    ) -> Result<(), EngineError> {
        let sl = self.slice(descriptor_idx, slot).ok_or_else(|| {
            EngineError::Runtime(format!("StateArena plane {descriptor_idx} slot {slot} OOB"))
        })?;
        crate::kv::nvme_cache::copy_dev_slice_h2d_chunked(&mut self.arena, list, sl, src, stage)
    }

    fn req_slice(&self, idx: usize, slot: usize) -> Result<DevSlice, EngineError> {
        self.slice(idx, slot)
            .ok_or_else(|| EngineError::Runtime(format!("StateArena plane {idx} slot {slot} OOB")))
    }

    pub(crate) fn copy_plane_slot_d2h(
        &self,
        list: &mut xedeek_gpu::ImmediateList,
        stage: &mut PinnedHostBuffer,
        idx: usize,
        slot: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        self.req_slice(idx, slot)?
            .copy_d2h(&self.arena, list, stage, 0, len, None, &[])?;
        Ok(list.synchronize()?)
    }

    pub(crate) fn copy_plane_to_arena(
        &self,
        (idx, slot): (usize, usize),
        (dst_arena, dst): (&mut DeviceArena, DevSlice),
        list: &mut xedeek_gpu::ImmediateList,
        len: usize,
    ) -> Result<(), EngineError> {
        Ok(self.req_slice(idx, slot)?.copy_d2d_to_slice(
            &self.arena,
            dst_arena,
            dst,
            list,
            len,
            None,
            &[],
        )?)
    }

    pub(crate) fn copy_from_arena_to_plane(
        &mut self,
        (idx, slot, off): (usize, usize, usize),
        (src_arena, src): (&DeviceArena, DevSlice),
        list: &mut xedeek_gpu::ImmediateList,
        len: usize,
    ) -> Result<(), EngineError> {
        let dst = self.req_slice(idx, slot)?.offset_bytes(off);
        Ok(src.copy_d2d_to_slice(src_arena, &mut self.arena, dst, list, len, None, &[])?)
    }

    pub(crate) fn zero_all_slabs(
        &mut self,
        list: &mut xedeek_gpu::ImmediateList,
    ) -> Result<(), EngineError> {
        self.arena
            .for_each_slab_mut(|s| list.fill_zero(s, None, &[]))?;
        Ok(list.synchronize()?)
    }

    /// Delegates to [`StateLayout::can_rewind_in_place`].
    #[must_use]
    pub fn can_rewind_in_place(&self, keep_tokens: usize, high_water_tokens: usize) -> bool {
        self.layout
            .can_rewind_in_place(keep_tokens, high_water_tokens)
    }

    /// Computes materialized snapshot segments for `slot` at `prefix_len` under `mask`.
    #[must_use]
    pub fn snapshot_segments(
        &self,
        slot: usize,
        prefix_len: usize,
        mask: SnapshotMask,
    ) -> Vec<SnapshotSegment> {
        if slot >= self.layout.max_slots {
            return Vec::new();
        }
        self.layout
            .collect_snapshot_segments(prefix_len, mask, |idx| {
                self.slice(idx, slot).unwrap_or_else(DevSlice::null)
            })
    }

    /// Delegates to [`StateLayout::requires_pre_step_snapshot`].
    #[must_use]
    pub fn requires_pre_step_snapshot(&self) -> bool {
        self.layout.requires_pre_step_snapshot()
    }

    /// Delegates to [`StateLayout::speculative_rollback_plan`].
    #[must_use]
    pub fn speculative_rollback_plan(&self) -> SpecRollbackPlan {
        self.layout.speculative_rollback_plan()
    }

    /// Zeroes every [`StateKind::RecurrentFixed`] descriptor belonging to `slot` and synchronizes.
    pub(crate) fn zero_slot_recurrent(
        &mut self,
        list: &mut xedeek_gpu::ImmediateList,
        slot: usize,
    ) -> Result<(), EngineError> {
        for (i, d) in self.layout.descriptors.iter().enumerate() {
            if let StateKind::RecurrentFixed { byte_len, .. } = d.kind {
                let s = if d.per_slot { slot } else { 0 };
                if let Some(&sl) = self.slices.get(i).and_then(|v| v.get(s)) {
                    sl.fill_zero(&mut self.arena, list, byte_len)?;
                }
            }
        }
        Ok(list.synchronize()?)
    }

    /// Captures (`src = None`) or restores (`src = Some`) snapshot segments for `(slot, prefix_len, mask)`.
    pub(crate) fn transfer_snapshot_segments(
        &mut self,
        list: &mut xedeek_gpu::ImmediateList,
        stage: &mut PinnedHostBuffer,
        (slot, len, mask): (usize, usize, SnapshotMask),
        src: Option<&[u8]>,
    ) -> Result<Vec<u8>, EngineError> {
        let segs = self.snapshot_segments(slot, len, mask);
        if let Some(bytes) = src {
            let mut off = 0usize;
            for s in segs {
                let b = bytes
                    .get(off..off + s.byte_len)
                    .ok_or_else(|| EngineError::Runtime("L1 snapshot truncated".into()))?;
                copy_dev_slice_h2d_chunked(&mut self.arena, list, s.slice, b, stage)?;
                off += s.byte_len;
            }
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(segs.iter().map(|s| s.byte_len).sum());
        for s in segs {
            copy_dev_slice_d2h_chunked(&self.arena, list, s.slice, s.byte_len, stage, &mut out)?;
        }
        Ok(out)
    }

    /// Appends an intra-arena D2D copy (`src -> dst`, `byte_len` bytes) to any [`ComputeSink`]
    /// (live `ImmediateList`, `CommandListGraph`, or offline `RecordingComputeSink`).
    pub fn copy_segment_d2d<S: ComputeSink>(
        &mut self,
        sink: &mut S,
        dst: DevSlice,
        src: DevSlice,
        byte_len: usize,
    ) -> Result<(), EngineError> {
        if byte_len == 0 {
            return Ok(());
        }
        sink.copy_d2d_arena(
            &mut self.arena,
            dst.alloc(),
            dst.inner_off(),
            src.alloc(),
            src.inner_off(),
            byte_len,
            None,
            &[],
        )?;
        Ok(())
    }

    /// Copies the leading `len` bytes of `(descriptor_idx, slot)` D2D into an external `DeviceBuffer`.
    pub(crate) fn copy_slot_to_buf(
        &self,
        descriptor_idx: usize,
        slot: usize,
        dst: &mut xedeek_gpu::DeviceBuffer,
        list: &mut xedeek_gpu::ImmediateList,
        len: usize,
    ) -> Result<(), EngineError> {
        if len == 0 {
            return Ok(());
        }
        let slice = self.slice(descriptor_idx, slot).ok_or_else(|| {
            EngineError::Runtime(format!(
                "missing StateArena slice idx={descriptor_idx} slot={slot}"
            ))
        })?;
        let src_off = slice.checked_slab_offset(&self.arena, len)?;
        let src_slab = self.arena.slab(slice.alloc().slab_idx)?;
        list.copy_d2d_at(dst, 0, src_slab, src_off, len, None, &[])?;
        Ok(())
    }

    /// Copies `len` bytes D2D from an external `DeviceBuffer` back into `(descriptor_idx, slot)`.
    pub(crate) fn copy_buf_to_slot(
        &mut self,
        descriptor_idx: usize,
        slot: usize,
        src: &xedeek_gpu::DeviceBuffer,
        list: &mut xedeek_gpu::ImmediateList,
        len: usize,
    ) -> Result<(), EngineError> {
        if len == 0 {
            return Ok(());
        }
        let slice = self.slice(descriptor_idx, slot).ok_or_else(|| {
            EngineError::Runtime(format!(
                "missing StateArena slice idx={descriptor_idx} slot={slot}"
            ))
        })?;
        let dst_off = slice.checked_slab_offset(&self.arena, len)?;
        let dst_slab = self.arena.slab_mut(slice.alloc().slab_idx)?;
        list.copy_d2d_at(dst_slab, dst_off, src, 0, len, None, &[])?;
        Ok(())
    }
}

fn resolve_state_arena(
    layout: StateLayout,
    arena: DeviceArena,
    allocs: Vec<Vec<ArenaAlloc>>,
) -> Result<StateArena, EngineError> {
    let mut slices = Vec::with_capacity(allocs.len());
    for slot_allocs in allocs {
        let mut resolved = Vec::with_capacity(slot_allocs.len());
        for alloc in slot_allocs {
            let s = if alloc == crate::causal_target::ZERO_ALLOC {
                DevSlice::null()
            } else {
                DevSlice::from_alloc(&arena, alloc)?
            };
            resolved.push(s);
        }
        slices.push(resolved);
    }
    let max_slots = layout.max_slots();
    Ok(StateArena {
        arena,
        layout,
        slices,
        slot_draft_policies: vec![DraftPolicy::None; max_slots],
    })
}

fn expand_schedule_visits(plan: &ModelPlan) -> Vec<usize> {
    match plan.schedule {
        ScheduleSpec::Linear => (0..plan.layers.len()).collect(),
        ScheduleSpec::Looped {
            start,
            end,
            repeats,
        } => {
            let (s, e) = (start as usize, end as usize);
            let mut visits = Vec::with_capacity(
                s + (e - s) * (repeats as usize) + plan.layers.len().saturating_sub(e),
            );
            visits.extend(0..s);
            for _ in 0..repeats {
                visits.extend(s..e);
            }
            visits.extend(e..plan.layers.len());
            visits
        }
    }
}

const fn q8_kv_bytes_per_tok(n_kv_heads: u32, head_dim: u32) -> usize {
    let kv = n_kv_heads as usize;
    let hd = head_dim as usize;
    let groups = if hd / 32 == 0 { 1 } else { hd / 32 };
    // K+V int8 payload + K+V FP16 per-32 scales.
    kv * (2 * hd + 4 * groups)
}

/// Bytes per token per DSA layer under `Q8_0` paged MQA-1 KV (`head_dim` int8 + FP16 scale per K/V)
/// plus FP16 Lightning Indexer keys (`idx_dim * 2`). For `head_dim=256, idx_dim=128`: `516 + 256 = 772 B`.
#[must_use]
pub const fn dsa_bytes_per_tok(head_dim: u32, idx_dim: u32) -> usize {
    // Q8_0 K (head_dim + 2 B FP16 scale) + Q8_0 V (head_dim + 2 B FP16 scale) + FP16 IK (idx_dim * 2).
    2 * ((head_dim as usize) + 2) + (idx_dim as usize) * 2
}

const fn mla_bytes_per_tok(kv_lora_rank: u32, qk_rope_head_dim: u32) -> usize {
    let rank = kv_lora_rank as usize;
    let groups = if rank / 32 == 0 { 1 } else { rank / 32 };
    // kv_c_i8 (rank) + kv_c_sc (groups * 2) + kv_k_pe (qk_rope_head_dim * 2).
    rank + groups * 2 + (qk_rope_head_dim as usize) * 2
}

fn sconv_ring_bytes(plan: &ModelPlan, mixer: &TokenMixerSpec) -> usize {
    let h = plan.dims.hidden_size as usize;
    let kv_dim = match *mixer {
        TokenMixerSpec::Gqa {
            n_kv_heads,
            head_dim,
            ..
        } => (n_kv_heads as usize) * (head_dim as usize),
        _ => 0,
    };
    // 4 FP16 rings: attn_sconv [slots, h], mlp_sconv [slots, h], k_sconv & v_sconv [slots, kv_dim].
    DEFAULT_SCONV_RING_SLOTS * 2 * (2 * h + 2 * kv_dim)
}

fn gqa_state_kind(
    n_kv_heads: u32,
    head_dim: u32,
    window: AttnWindow,
    qsa_indexer: bool,
    (is_wide_res, is_dhc, is_looped): (bool, bool, bool),
) -> StateKind {
    let (page_tokens, bytes_per_tok, ring_cap, win_opt) = if is_wide_res && qsa_indexer {
        (1, dsa_bytes_per_tok(head_dim, 128), None, None)
    } else if is_looped {
        let (rc, wo) = match window {
            AttnWindow::Sliding(w) => (Some(w as usize), Some(w as usize)),
            AttnWindow::Full => (None, None),
        };
        (1, q8_kv_bytes_per_tok(n_kv_heads, head_dim), rc, wo)
    } else {
        let (rc, wo) = match window {
            AttnWindow::Sliding(w) => {
                let swa = w as usize;
                let cap = swa
                    .saturating_add(DEFAULT_SWA_RING_HEADROOM_TOKENS)
                    .div_ceil(KV_PAGE_TOKENS)
                    * KV_PAGE_TOKENS;
                (Some(cap), Some(swa))
            }
            AttnWindow::Full => (None, None),
        };
        let bpt = q8_kv_bytes_per_tok(n_kv_heads, head_dim)
            + if is_dhc && qsa_indexer {
                4 * 128 * 2
            } else {
                0
            };
        (KV_PAGE_TOKENS, bpt, rc, wo)
    };
    StateKind::AppendOnlyPaged {
        page_tokens,
        bytes_per_tok,
        ring_cap,
        window: win_opt,
        token_bias: 0,
    }
}

fn push_recurrent_descriptor(
    layout: &mut StateLayout,
    visit_idx: usize,
    prefix: &str,
    byte_len: usize,
    rollback: RollbackKind,
) {
    layout.push(
        format!("{prefix}.v{visit_idx}"),
        StateKind::RecurrentFixed {
            byte_len,
            ring: None,
            rollback,
        },
        true,
        Some(visit_idx),
    );
}

fn push_mixer_descriptors(
    layout: &mut StateLayout,
    visit_idx: usize,
    mixer: &TokenMixerSpec,
    flags: (bool, bool, bool),
) {
    let (_, is_dhc, _) = flags;
    match *mixer {
        TokenMixerSpec::Gqa {
            n_kv_heads,
            head_dim,
            window,
            qsa_indexer,
            kv_source_layer: None,
            ..
        } => {
            let kind = gqa_state_kind(n_kv_heads, head_dim, window, qsa_indexer, flags);
            layout.push(format!("kv.v{visit_idx}"), kind, true, Some(visit_idx));
        }
        TokenMixerSpec::Gqa {
            kv_source_layer: Some(_),
            ..
        }
        | TokenMixerSpec::None => {}
        TokenMixerSpec::Mla {
            kv_lora_rank,
            qk_rope_head_dim,
            ..
        } => {
            layout.push(
                format!("mla_kv.v{visit_idx}"),
                StateKind::AppendOnlyPaged {
                    page_tokens: 1,
                    bytes_per_tok: mla_bytes_per_tok(kv_lora_rank, qk_rope_head_dim),
                    ring_cap: None,
                    window: None,
                    token_bias: 0,
                },
                true,
                Some(visit_idx),
            );
        }
        TokenMixerSpec::Gdn {
            n_k_heads,
            n_v_heads,
            head_dim,
            conv_k,
            ..
        } => {
            let conv_ch = (2 * (n_k_heads as usize) + (n_v_heads as usize)) * (head_dim as usize);
            let conv_bytes = conv_ch * (conv_k as usize).saturating_sub(1) * 2;
            let rec_bytes = (n_v_heads as usize) * (head_dim as usize) * (head_dim as usize) * 4;
            let rb = if is_dhc {
                RollbackKind::PingPong
            } else {
                RollbackKind::SnapshotReplay
            };
            push_recurrent_descriptor(layout, visit_idx, "gdn", conv_bytes + rec_bytes, rb);
        }
        TokenMixerSpec::Gdp {
            n_heads,
            qk_head_dim,
            v_head_dim,
            conv_k,
        } => {
            let conv_ch = (n_heads as usize) * (2 * (qk_head_dim as usize) + (v_head_dim as usize));
            let conv_bytes = (conv_k as usize) * conv_ch * 2;
            let rec_bytes = (n_heads as usize) * (qk_head_dim as usize) * (v_head_dim as usize) * 4;
            push_recurrent_descriptor(
                layout,
                visit_idx,
                "gdp",
                conv_bytes + rec_bytes,
                RollbackKind::PreStepSnapshots,
            );
        }
        TokenMixerSpec::Mamba2 {
            n_heads,
            head_dim,
            ssm_state_size,
            n_groups,
            conv_k,
            ..
        } => {
            let d_inner = (n_heads as usize) * (head_dim as usize);
            let conv_dim = d_inner + 2 * (n_groups as usize) * (ssm_state_size as usize);
            let conv_bytes = (conv_k as usize) * conv_dim * 2;
            let ssm_bytes = d_inner * (ssm_state_size as usize) * 4;
            push_recurrent_descriptor(
                layout,
                visit_idx,
                "mamba2",
                conv_bytes + ssm_bytes,
                RollbackKind::SnapshotReplay,
            );
        }
    }
}

#[cfg(test)]
mod tests;
