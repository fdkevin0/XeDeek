//! Hardware-backed [`CausalTarget`] trait, auxiliary capture buffers, and stream/spec metric
//! helpers shared by `causal_actor`, `flash_next_actor`, `dflash2`, and target runners.

use std::sync::Arc;

pub use crate::policy::AdaptiveKMode;
use bytemuck::cast_slice;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
pub(crate) use xedeek_core::ExpertQuant;
use xedeek_cpu::MoeWeightFormat;
use xedeek_gpu::{
    ArenaAccess, ArenaAlloc, ArenaId, ComputeSink, DevBufMut, DevBufRef, DeviceArena, DeviceBuffer,
    Event, EventPool, ImmediateList, KernelCatalog, L0Context, L0Error, L0Result, L0Runtime,
    PinnedHostBuffer,
};
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, MultimodalEmbedding, MultimodalSpanKey, PromptCachePlan,
    ResponseFormatMode, TokenBatch,
};
use xedeek_runtime::sampler::{
    compute_token_logprob, CanonicalByteEncoder, SamplingParams, StructuredOutputFactory,
    StructuredOutputMask, TokenLogprob, TokenSampler,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::telemetry::op_profiler::{
    record_sample, run_op_profile_loop, OpProfileReport, NUM_OP_CLASSES,
};
use crate::EngineError;

/// Top-K candidates returned per verified token by GPU verify paths (`LmHeadDevice`).
pub const LM_VERIFY_TOPK: usize = 64;

/// Maximum batch size for speculative verification (`M=1..=8`).
pub const MAX_VERIFY_M: usize = 8;

/// Null [`ArenaAlloc`] placeholder prior to reservation.
pub const ZERO_ALLOC: ArenaAlloc = ArenaAlloc {
    slab_idx: 0,
    offset: 0,
    size: 0,
};

/// Sub-slice of a [`DeviceArena`] allocation carrying its GPU virtual address,
/// slab location, and owning [`ArenaId`] generation for safe Level Zero DMA and typed views.
#[derive(Debug, Clone, Copy)]
pub struct DevSlice {
    addr: u64,
    alloc: ArenaAlloc,
    inner_off: usize,
    arena_id: Option<ArenaId>,
}

impl Default for DevSlice {
    fn default() -> Self {
        Self::null()
    }
}

impl DevSlice {
    /// Creates an empty null slice (`addr == 0`).
    #[must_use]
    pub const fn null() -> Self {
        Self {
            addr: 0,
            alloc: ZERO_ALLOC,
            inner_off: 0,
            arena_id: None,
        }
    }

    /// Sum of allocated device bytes across all non-null slices in `slices`.
    #[inline]
    #[must_use]
    pub(crate) fn total_bytes(slices: &[Self]) -> u64 {
        slices
            .iter()
            .map(|s| u64::from(!s.is_null()) * s.alloc_bytes() as u64)
            .sum()
    }

    /// Resolves a materialized `ArenaAlloc` into a [`DevSlice`] tagged with `arena.arena_id()`.
    pub fn from_alloc(arena: &DeviceArena, alloc: ArenaAlloc) -> L0Result<Self> {
        Ok(Self {
            addr: arena.device_addr(alloc)?,
            alloc,
            inner_off: 0,
            arena_id: Some(arena.arena_id()),
        })
    }

    /// Test-only constructor for synthetic unbacked addresses.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn from_raw_test_addr(addr: u64) -> Self {
        Self {
            addr,
            ..Self::null()
        }
    }

    /// Test-only constructor for synthetic arena resolvers.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn from_synthetic_test(addr: u64, alloc: ArenaAlloc) -> Self {
        Self {
            addr,
            alloc,
            inner_off: 0,
            arena_id: None,
        }
    }

    /// Returns the raw device virtual address (`0` when null).
    pub const fn addr(self) -> u64 {
        self.addr
    }
    /// Returns `true` when this slice is unset (`addr == 0`).
    pub const fn is_null(self) -> bool {
        self.addr == 0
    }
    /// Returns the owning [`ArenaAlloc`] handle.
    pub const fn alloc(self) -> ArenaAlloc {
        self.alloc
    }
    /// Returns the byte offset inside [`Self::alloc`].
    pub const fn inner_off(self) -> usize {
        self.inner_off
    }
    /// Returns the owning [`ArenaId`] generation (`None` for null/synthetic slices).
    pub const fn arena_id(self) -> Option<ArenaId> {
        self.arena_id
    }

    /// Returns a byte-offset sub-slice inside the same allocation, preserving [`Self::arena_id`].
    pub const fn offset_bytes(self, byte_off: usize) -> Self {
        Self {
            addr: self.addr + (byte_off as u64),
            inner_off: self.inner_off + byte_off,
            ..self
        }
    }

    /// Checked byte-offset sub-slice inside `self.alloc`, rejecting null, overflow, or OOB.
    pub fn checked_offset_bytes(self, byte_off: usize) -> L0Result<Self> {
        match (
            self.addr != 0,
            self.inner_off.checked_add(byte_off),
            self.addr.checked_add(byte_off as u64),
        ) {
            (true, Some(inner_off), Some(addr)) if inner_off <= self.alloc.size => Ok(Self {
                addr,
                inner_off,
                ..self
            }),
            _ => Err(L0Error::InvalidArgument(
                "DevSlice::checked_offset_bytes out of bounds".into(),
            )),
        }
    }

    /// Returns the reserved byte size of the backing [`ArenaAlloc`].
    pub const fn alloc_bytes(self) -> usize {
        self.alloc.size
    }

    /// Validates that `self` belongs to `arena` and covers at least `min_bytes`, returning its address.
    pub fn checked_addr(self, arena: &DeviceArena, min_bytes: usize) -> L0Result<u64> {
        let _ = self.checked_slab_offset(arena, min_bytes)?;
        let exp = arena
            .device_addr(self.alloc)?
            .checked_add(self.inner_off as u64);
        (self.addr != 0 && exp == Some(self.addr))
            .then_some(self.addr)
            .ok_or_else(|| L0Error::InvalidArgument("DevSlice::checked_addr mismatch".into()))
    }

    pub(crate) fn checked_slab_offset(self, arena: &DeviceArena, len: usize) -> L0Result<usize> {
        let id = self.require_arena_id()?;
        let end = self
            .inner_off
            .checked_add(len)
            .filter(|&e| e <= self.alloc.size);
        match (
            id == arena.arena_id(),
            end,
            self.alloc.offset.checked_add(self.inner_off),
        ) {
            (true, Some(_), Some(off)) => Ok(off),
            _ => Err(L0Error::InvalidArgument(
                "DevSlice out of bounds or arena mismatch".into(),
            )),
        }
    }

    /// Returns `Some(self.addr)` if non-zero, otherwise `None`.
    #[must_use]
    pub const fn opt_addr(self) -> Option<u64> {
        if self.addr == 0 {
            None
        } else {
            Some(self.addr)
        }
    }

    fn require_arena_id(self) -> L0Result<ArenaId> {
        self.arena_id.ok_or_else(|| {
            L0Error::InvalidArgument(
                "DevSlice has no owning ArenaId (null or unbacked slice cannot be borrowed typed)"
                    .into(),
            )
        })
    }

    /// Enqueues a device-to-device copy from `self` (`src_arena`) into `dst` (`dst_arena`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Level Zero DMA operands and event sync"
    )]
    pub fn copy_d2d_to_slice(
        self,
        src_arena: &DeviceArena,
        dst_arena: &mut DeviceArena,
        dst: Self,
        list: &mut ImmediateList,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if len == 0 {
            return Ok(());
        }
        let (so, doff) = (
            self.checked_slab_offset(src_arena, len)?,
            dst.checked_slab_offset(dst_arena, len)?,
        );
        list.copy_d2d_at(
            dst_arena.slab_mut(dst.alloc.slab_idx)?,
            doff,
            src_arena.slab(self.alloc.slab_idx)?,
            so,
            len,
            signal,
            wait,
        )
    }

    /// Enqueues a bounds-checked same-arena D2D copy from `self` to `dst` through any [`ComputeSink`].
    pub fn copy_d2d_same_arena<S: ComputeSink + ?Sized>(
        self,
        arena: &mut DeviceArena,
        dst: Self,
        sink: &mut S,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if len == 0 {
            return Ok(());
        }
        let _ = (
            self.checked_slab_offset(arena, len)?,
            dst.checked_slab_offset(arena, len)?,
        );
        sink.copy_d2d_arena(
            arena,
            dst.alloc,
            dst.inner_off,
            self.alloc,
            self.inner_off,
            len,
            signal,
            wait,
        )
    }

    /// Zero-fills `len` bytes starting at `self` inside `arena`.
    pub fn fill_zero(
        self,
        arena: &mut DeviceArena,
        list: &mut ImmediateList,
        len: usize,
    ) -> L0Result<()> {
        if len == 0 {
            return Ok(());
        }
        let off = self.checked_slab_offset(arena, len)?;
        list.fill_zero_at(arena.slab_mut(self.alloc.slab_idx)?, off, len, None, &[])
    }
}

macro_rules! impl_dev_slice_borrow {
    ($($(#[$doc:meta])* $name:ident<$($lt:lifetime,)? $t:ident>($owner:ty => $ret:ty, $call:ident);)*) => {
        impl DevSlice {
            $(
                $(#[$doc])*
                pub fn $name<$($lt,)? $t>(self, owner: $owner, len_elems: usize) -> L0Result<$ret> {
                    owner.$call(self.require_arena_id()?, self.alloc, self.inner_off, len_elems)
                }
            )*
        }
    };
}

impl_dev_slice_borrow! {
    /// Resolves `len_elems` elements of `T` as a read-only [`DevBufRef`] enforcing [`ArenaId`].
    as_typed_ref<T>(&DeviceArena => DevBufRef<'_, T>, resolve_alloc_ref_checked);
    /// Resolves `len_elems` elements of `T` as an exclusive [`DevBufMut`] enforcing [`ArenaId`].
    as_typed_mut<T>(&mut DeviceArena => DevBufMut<'_, T>, resolve_alloc_mut_checked);
    /// Borrows `len_elems` elements of `T` as a read-only [`DevBufRef`] from [`ArenaAccess`].
    borrow_ref<'a, T>(&mut ArenaAccess<'a> => DevBufRef<'a, T>, ref_alloc_checked);
    /// Borrows `len_elems` elements of `T` as an exclusive [`DevBufMut`] from [`ArenaAccess`].
    borrow_mut<'a, T>(&mut ArenaAccess<'a> => DevBufMut<'a, T>, mut_alloc_checked);
}

macro_rules! impl_dev_slice_dma {
    ($($(#[$d:meta])* $name:ident($a_ty:ty, $b_ty:ty, $slab:ident, $copy:ident, $skip:expr, $dir:tt);)*) => {
        impl DevSlice {
            $(
                $(#[$d])*
                #[expect(clippy::too_many_arguments, reason = "Level Zero DMA operands")]
                pub fn $name(self, arena: $a_ty, list: &mut ImmediateList, buf: $b_ty, buf_offset: usize, len: usize, signal: Option<&Event>, wait: &[&Event]) -> L0Result<()> {
                    if $skip && len == 0 { return Ok(()); }
                    let off = self.checked_slab_offset(arena, len)?;
                    let slab = arena.$slab(self.alloc.slab_idx)?;
                    impl_dev_slice_dma!(@call list, $copy, slab, off, buf, buf_offset, len, signal, wait, $dir)
                }
            )*
        }
    };
    (@call $l:ident, $c:ident, $s:ident, $so:ident, $b:ident, $bo:ident, $n:ident, $sig:ident, $w:ident, to_slab) => { $l.$c($s, $so, $b, $bo, $n, $sig, $w) };
    (@call $l:ident, $c:ident, $s:ident, $so:ident, $b:ident, $bo:ident, $n:ident, $sig:ident, $w:ident, from_slab) => { $l.$c($b, $bo, $s, $so, $n, $sig, $w) };
}

impl_dev_slice_dma! {
    /// Enqueues an H2D copy from `buf[buf_offset..buf_offset + len]` into `self`.
    copy_h2d(&mut DeviceArena, &PinnedHostBuffer, slab_mut, copy_h2d_at, true, to_slab);
    /// Enqueues a D2H copy from `self` into `buf[buf_offset..buf_offset + len]`.
    copy_d2h(&DeviceArena, &mut PinnedHostBuffer, slab, copy_d2h_at, true, from_slab);
    /// Enqueues a D2D copy from `self` into `buf[buf_offset..buf_offset + len]`.
    copy_d2d_to_buf(&DeviceArena, &mut DeviceBuffer, slab, copy_d2d_at, false, from_slab);
    /// Enqueues a D2D copy from `buf[buf_offset..buf_offset + len]` into `self`.
    copy_d2d_from_buf(&mut DeviceArena, &DeviceBuffer, slab_mut, copy_d2d_at, false, to_slab);
}

/// Aligns `n` up to `64 B`.
#[inline]
pub const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

const UPLOAD_RING_SLAB_BYTES: usize = 32 * 1024 * 1024;

struct StagingSlot {
    buf: PinnedHostBuffer,
    done: Event,
    used: usize,
    in_flight: bool,
}

/// Reusable double-buffered pinned host staging ring for zero-churn bulk H2D weight uploads.
///
/// Packs tensors sequentially into two `32 MiB` pinned host slabs with asynchronous Level Zero
/// event overlap, replacing hundreds of per-tensor `zeMemAllocHost` + `list.synchronize()` +
/// `zeMemFree` round-trips with one final synchronization in [`Self::finish`].
pub(crate) struct UploadStagingRing {
    _pool: EventPool,
    slots: [StagingSlot; 2],
    cur: usize,
    slab_cap: usize,
}

impl UploadStagingRing {
    /// Allocates a double-buffered pinned staging ring (`2 × 32 MiB`) on `ctx`.
    pub(crate) fn new(ctx: &L0Context) -> Result<Self, EngineError> {
        Self::with_slab_bytes(ctx, UPLOAD_RING_SLAB_BYTES)
    }

    /// Allocates a double-buffered pinned staging ring with custom per-slab capacity.
    pub(crate) fn with_slab_bytes(ctx: &L0Context, slab_bytes: usize) -> Result<Self, EngineError> {
        let slab_cap = align64(slab_bytes.max(64 * 1024));
        let pool = EventPool::new(ctx, 2)?;
        let slots = [
            StagingSlot {
                buf: PinnedHostBuffer::alloc_aligned(ctx, slab_cap)?,
                done: pool.create_event()?,
                used: 0,
                in_flight: false,
            },
            StagingSlot {
                buf: PinnedHostBuffer::alloc_aligned(ctx, slab_cap)?,
                done: pool.create_event()?,
                used: 0,
                in_flight: false,
            },
        ];
        Ok(Self {
            _pool: pool,
            slots,
            cur: 0,
            slab_cap,
        })
    }

    fn enqueue_chunked<F>(
        &mut self,
        list: &mut ImmediateList,
        bytes: &[u8],
        mut copy_fn: F,
    ) -> Result<(), EngineError>
    where
        F: FnMut(&mut ImmediateList, &PinnedHostBuffer, usize, usize, usize) -> L0Result<()>,
    {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut off = 0usize;
        while off < bytes.len() {
            let slot = &mut self.slots[self.cur];
            if slot.in_flight {
                slot.done.wait()?;
                slot.done.reset()?;
                slot.used = 0;
                slot.in_flight = false;
            }
            let avail = self.slab_cap - slot.used;
            if avail == 0 {
                list.barrier(Some(&slot.done), &[])?;
                slot.in_flight = true;
                self.cur ^= 1;
                continue;
            }
            let n = (bytes.len() - off).min(avail);
            let src_off = slot.used;
            slot.buf.as_bytes_mut()[src_off..src_off + n].copy_from_slice(&bytes[off..off + n]);
            copy_fn(list, &slot.buf, src_off, off, n)?;
            slot.used = align64(src_off + n).min(self.slab_cap);
            off += n;
            if slot.used == self.slab_cap {
                list.barrier(Some(&slot.done), &[])?;
                slot.in_flight = true;
                self.cur ^= 1;
            }
        }
        Ok(())
    }

    /// Asynchronously enqueues host `bytes` into `dst` inside `arena`.
    pub(crate) fn enqueue_bytes(
        &mut self,
        arena: &mut DeviceArena,
        list: &mut ImmediateList,
        dst: DevSlice,
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        self.enqueue_chunked(list, bytes, |list, stage, src_off, dst_off, len| {
            dst.offset_bytes(dst_off)
                .copy_h2d(arena, list, stage, src_off, len, None, &[])
        })
    }

    /// Asynchronously enqueues an FP32 host slice into `dst` inside `arena`.
    pub(crate) fn enqueue_f32(
        &mut self,
        arena: &mut DeviceArena,
        list: &mut ImmediateList,
        dst: DevSlice,
        vals: &[f32],
    ) -> Result<(), EngineError> {
        self.enqueue_bytes(arena, list, dst, cast_slice(vals))
    }

    /// Asynchronously enqueues host `bytes` into a standalone [`DeviceBuffer`].
    pub(crate) fn enqueue_device_buffer(
        &mut self,
        list: &mut ImmediateList,
        dst: &mut DeviceBuffer,
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        self.enqueue_chunked(list, bytes, |list, stage, src_off, dst_off, len| {
            list.copy_h2d_at(dst, dst_off, stage, src_off, len, None, &[])
        })
    }

    /// Synchronizes `list` so all staged H2D transfers complete before reusing or dropping the ring.
    pub(crate) fn finish(&mut self, list: &mut ImmediateList) -> Result<(), EngineError> {
        list.synchronize()?;
        for slot in &mut self.slots {
            if slot.in_flight {
                slot.done.reset()?;
                slot.in_flight = false;
            }
            slot.used = 0;
        }
        self.cur = 0;
        Ok(())
    }
}

/// Runs `f` with a reusable [`UploadStagingRing`], guaranteeing `ring.finish(list)` executes even
/// if `f` returns an early error so pinned slabs are never freed while GPU DMA is in flight.
pub(crate) fn with_upload_ring<T>(
    ctx: &L0Context,
    list: &mut ImmediateList,
    f: impl FnOnce(&mut UploadStagingRing, &mut ImmediateList) -> Result<T, EngineError>,
) -> Result<T, EngineError> {
    let mut ring = UploadStagingRing::new(ctx)?;
    let res = f(&mut ring, list);
    let fin = ring.finish(list);
    match (res, fin) {
        (Ok(val), Ok(())) => Ok(val),
        (Err(err), _) | (Ok(_), Err(err)) => Err(err),
    }
}

/// Uploads arbitrary host bytes into a [`DevSlice`] inside `arena` via `ring`.
#[inline]
pub(crate) fn upload_bytes_arena(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    dst: DevSlice,
    bytes: &[u8],
) -> Result<(), EngineError> {
    ring.enqueue_bytes(arena, list, dst, bytes)
}

/// Uploads an FP32 host slice into a [`DevSlice`] inside `arena` via `ring`.
#[inline]
pub(crate) fn upload_f32_arena(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    dst: DevSlice,
    vals: &[f32],
) -> Result<(), EngineError> {
    ring.enqueue_f32(arena, list, dst, vals)
}

/// Returns the argmax index of `logits`, breaking ties toward the smallest index.
#[inline]
pub(crate) fn argmax_tie_smallest(logits: &[f32]) -> i32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as i32
}

/// Greedy parity output returned by `forward_greedy_parity`.
#[derive(Debug, Clone)]
pub struct ParityOutput {
    /// Full FP32 logits evaluated at the final prompt token.
    pub prefill_last_logits: Vec<f32>,
    /// Greedy token sequence generated after the prompt (`gen_steps` tokens).
    pub generated_ids: Vec<i32>,
    /// Prefill wall latency in milliseconds.
    pub prefill_ms: f64,
    /// Autoregressive decode wall latency in milliseconds.
    pub decode_ms: f64,
}

/// Prefix-cached greedy parity output returned by `CompiledRunner::forward_greedy_parity_cached`.
#[derive(Debug, Clone)]
pub struct CachedParityOutput {
    /// Logits, generated token IDs, and prefill/decode timings.
    pub parity: ParityOutput,
    /// Prefix cache hit tier (`0`=miss, `1`=L1 VRAM, `2`=L2 NVMe).
    pub cache_tier: i32,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: usize,
    /// Snapshot restoration latency in milliseconds.
    pub restore_ms: f64,
}

/// Parse CLI/preset `--adaptive-k` name (`"off"`, `"streak"`, `"calibrated"`).
#[must_use]
pub fn parse_adaptive_k_mode(name: &str) -> AdaptiveKMode {
    match name.trim().to_ascii_lowercase().as_str() {
        "off" => AdaptiveKMode::Off,
        "streak" => AdaptiveKMode::Streak,
        _ => AdaptiveKMode::Calibrated,
    }
}

/// Configuration for `SpeculativeDecoder` and shared `ManagedCausalEngine` spec decode.
#[derive(Debug, Clone, Copy)]
pub struct SpecDecodeConfig {
    /// Base neural draft burst length (`1..=7`, default `5`).
    pub draft_k: usize,
    /// Adaptive-K controller mode (default `AdaptiveKMode::Calibrated`).
    pub adaptive_k: AdaptiveKMode,
    /// Cumulative confidence survival threshold (`0.0` disables, default `0.05`).
    pub draft_conf: f32,
    /// Max 3-gram suffix chain tokens appended after neural draft (`0..=7`, default `3`).
    pub lookup_chain: usize,
    /// Enable zero-VRAM 4-gram prompt-lookup fast path (default `true`).
    pub use_prompt_lookup: bool,
}

impl Default for SpecDecodeConfig {
    fn default() -> Self {
        Self {
            draft_k: 5,
            adaptive_k: AdaptiveKMode::Calibrated,
            draft_conf: 0.05,
            lookup_chain: 3,
            use_prompt_lookup: true,
        }
    }
}

/// Telemetry emitted by `SpeculativeDecoder::generate`.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeStats {
    /// Prompt prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Cumulative draft stage duration in milliseconds.
    pub draft_ms: f64,
    /// Cumulative target verification and rollback duration in milliseconds.
    pub verify_ms: f64,
    /// Total end-to-end decode loop duration in milliseconds.
    pub decode_ms: f64,
    /// Number of verification rounds executed.
    pub verify_rounds: usize,
    /// Total draft tokens proposed across all rounds.
    pub total_draft_proposed: usize,
    /// Total draft tokens accepted across all rounds.
    pub total_draft_accepted: usize,
    /// Total tokens emitted after prefill (including bonus tokens).
    pub total_emitted: usize,
    /// Rounds served by the zero-VRAM prompt-lookup matcher.
    pub lookup_rounds: usize,
    /// Draft tokens accepted from prompt-lookup rounds.
    pub lookup_accepted: usize,
    /// Histogram of selected burst sizes `k` in `0..=8`.
    pub k_choice_counts: [u64; 9],
    /// Whether generation terminated early due to stream cancellation.
    pub cancelled: bool,
}

/// Borrowed, bounds-checked device weight buffers for a single [`xedeek_core::WeightQuant`] projection.
#[derive(Debug, Clone, Copy)]
pub enum LinearWeightData<'a> {
    /// Row-major FP16 weights `[out_features, in_features]`.
    F16 {
        /// FP16 weights (`out_features * in_features` elements).
        weight: DevBufRef<'a, u16>,
    },
    /// Packed `W4A16_G128` weights and FP16 group scales.
    W4A16G128 {
        /// Packed 4-bit weights (`out_features * (in_features / 8)` `u32` words).
        qweight: DevBufRef<'a, u32>,
        /// FP16 group scales (`out_features * (in_features / 128)` `u16` values).
        scales: DevBufRef<'a, u16>,
    },
    /// Packed asymmetric `W4A16_G32` weights and scale/min metadata.
    W4A16G32Asym {
        /// Packed 4-bit weights (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// Scale/min metadata (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
    },
    /// Packed `Q8_0_G128` weights and FP16 group scales.
    Q8G128 {
        /// Packed 8-bit weights (`out_features * (in_features / 4)` `u32` words).
        qweight: DevBufRef<'a, u32>,
        /// FP16 group scales (`out_features * (in_features / 128)` `u16` values).
        scales: DevBufRef<'a, u16>,
    },
    /// Packed `NVFP4_G16` weights, E4M3 group scales, and per-tensor FP32 global scale.
    Nvfp4G16 {
        /// Packed 4-bit weights (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// E4M3 group scales (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
        /// Per-tensor FP32 global scale (`weight_scale_2`).
        global_scale: f32,
    },
    /// Packed `MXFP8_G32` weights (`FP8 E4M3FN` + `UE8M0` group-32 scales).
    Mxfp8G32 {
        /// Packed FP8 weights (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// Packed UE8M0 group-32 scales (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
    },
    /// Packed `FP8_E4M3` weights (`FP8 E4M3FN` + per-channel / per-tensor FP32 scales `[n]`).
    Fp8E4M3 {
        /// Packed FP8 weights (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// Per-output-channel FP32 scales (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
    },
    /// Packed GGUF `Q6_K` super-block weights (`ql` + `qh` + `scales` + `d`).
    Q6K {
        /// Packed Q6_K `ql` bytes (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// Packed Q6_K `qh` + `scales` + `d` metadata (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
    },
    /// Packed GGUF `Q5_K` super-block weights (`qs` + `qh` + `scales` + `d`/`dmin`).
    Q5K {
        /// Packed Q5_K `qs` bytes (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// Packed Q5_K `qh` + `scales` + `d`/`dmin` metadata (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
    },
    /// Packed native low-bit GGUF super-block weights (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`).
    LowBit {
        /// Native low-bit [`xedeek_core::WeightQuant`].
        quant: xedeek_core::WeightQuant,
        /// Packed `u32` weight/grid bytes (`qweight_bytes(n, k)` bytes).
        qweight: DevBufRef<'a, u8>,
        /// Packed `u8` super-block scale bytes (`scale_bytes(n, k)` bytes).
        scales: DevBufRef<'a, u8>,
    },
}

/// Borrowed, typed, dimension-validated linear projection weight `[out_features, in_features]`.
#[derive(Debug, Clone, Copy)]
pub struct LinearWeightRef<'a> {
    /// Typed weight and scale buffer views.
    pub data: LinearWeightData<'a>,
    /// Output projection width (`N > 0`).
    pub out_features: i32,
    /// Input projection width (`K > 0`).
    pub in_features: i32,
}

/// Borrowed Target execution context passed to `DFlash2Runner::draft_step_ref`
/// so all target runners share `DFlash2Runner` without depending on `Qwen38FlashNext`'s `LoadedModel`.
pub struct DFlashTargetRef<'a> {
    /// Level Zero execution runtime owning Compute and Copy immediate command lists.
    pub runtime: &'a mut L0Runtime,
    /// Preloaded native `.zebin` kernel catalog.
    pub catalog: &'a KernelCatalog,
    /// Raw FP16 `embed_tokens` slice (`[vocab_size, hidden_size]` little-endian FP16 bytes).
    pub embed_mmap: &'a [u8],
    /// Borrowed, typed Target LM head weights.
    pub lm_head: LinearWeightRef<'a>,
    /// Full vocabulary size (`embed_tokens` row count).
    pub vocab_size: u32,
    /// Active LM head vocabulary size (`<= vocab_size`).
    pub active_vocab: u32,
    /// Optional FP32 logits scratch (`>= (block_size - 1) * active_vocab * 4` bytes)
    /// when `lm_head.quant() == WeightQuant::Q8G128` and the drafter shares Target's LM head.
    pub logits_f32_scratch: Option<u64>,
    /// Optional borrowed `[max_m, num_aux, hidden]` FP16 aux hidden capture buffer.
    pub aux_hidden: Option<DevBufRef<'a, u16>>,
}

/// Lazy device buffer (`0 B` VRAM until [`AuxCaptureBuf::ensure_allocated`]) capturing
/// multi-layer Target hidden states `[m, num_aux, hidden]` FP16 for DFlash2 / EAGLE-3.
#[derive(Default)]
pub struct AuxCaptureBuf {
    d_aux_hidden: Option<DeviceBuffer>,
    aux_layer_ids: Vec<u32>,
    slot_for_layer: Vec<i32>,
    hidden: usize,
    max_m: usize,
}

impl AuxCaptureBuf {
    /// Creates an unallocated `AuxCaptureBuf` consuming `0 B` VRAM.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            d_aux_hidden: None,
            aux_layer_ids: Vec::new(),
            slot_for_layer: Vec::new(),
            hidden: 0,
            max_m: 0,
        }
    }

    /// Lazily allocates `[max_m, aux_layer_ids.len(), hidden]` FP16 device storage if needed.
    pub fn ensure_allocated(
        &mut self,
        ctx: &L0Context,
        max_m: usize,
        aux_layer_ids: &[u32],
        hidden: usize,
        num_total_layers: usize,
    ) -> Result<(), EngineError> {
        if self.d_aux_hidden.is_some()
            && self.aux_layer_ids == aux_layer_ids
            && self.hidden == hidden
            && self.max_m >= max_m
        {
            return Ok(());
        }
        if aux_layer_ids.is_empty() || hidden == 0 || max_m == 0 {
            return Err(EngineError::Runtime(
                "AuxCaptureBuf invalid dimensions".into(),
            ));
        }
        let mut slot_map = vec![-1i32; num_total_layers];
        for (slot, &lid) in aux_layer_ids.iter().enumerate() {
            let idx = lid as usize;
            if idx >= num_total_layers {
                return Err(EngineError::Runtime(format!(
                    "aux_layer_id {lid} out of range (num_layers={num_total_layers})"
                )));
            }
            slot_map[idx] = slot as i32;
        }
        let bytes = max_m * aux_layer_ids.len() * hidden * 2;
        if self.d_aux_hidden.as_ref().is_none_or(|b| b.len() < bytes) {
            self.d_aux_hidden = Some(DeviceBuffer::alloc_aligned(ctx, bytes)?);
        }
        self.aux_layer_ids = aux_layer_ids.to_vec();
        self.slot_for_layer = slot_map;
        self.hidden = hidden;
        self.max_m = max_m;
        Ok(())
    }

    /// Borrows `[max_m, num_aux, hidden]` FP16 aux hidden states as a bounds-checked [`DevBufRef`].
    pub fn as_f16_ref(&self) -> Result<DevBufRef<'_, u16>, EngineError> {
        let buf = self
            .d_aux_hidden
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("AuxCaptureBuf not allocated".into()))?;
        let elems = self.max_m * self.aux_layer_ids.len() * self.hidden;
        buf.typed_subslice_ref::<u16>(0, elems)
            .map_err(EngineError::from)
    }
    /// Device address of `[max_m, num_aux, hidden]` buffer (`0` if unallocated).
    #[inline]
    #[must_use]
    pub fn addr(&self) -> u64 {
        self.d_aux_hidden
            .as_ref()
            .map_or(0, DeviceBuffer::device_addr)
    }
    /// Allocated VRAM bytes (`0` if unallocated).
    #[inline]
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.d_aux_hidden.as_ref().map_or(0, |b| b.len() as u64)
    }
    /// Returns the auxiliary slot index for `layer_idx`, or `None` if uncaptured.
    #[inline]
    #[must_use]
    pub fn slot_for_layer(&self, layer_idx: usize) -> Option<i32> {
        self.slot_for_layer
            .get(layer_idx)
            .copied()
            .filter(|&s| s >= 0)
    }

    /// Captures `residual_dev[m, hidden]` into `aux_hidden` if `layer_idx` is a registered aux layer.
    pub fn capture_layer<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        layer_idx: usize,
        residual_dev: u64,
        m: i32,
    ) -> Result<(), EngineError> {
        let Some(slot) = self.slot_for_layer(layer_idx) else {
            return Ok(());
        };
        let aux_addr = self.addr();
        if aux_addr == 0 {
            return Err(EngineError::Runtime("AuxCaptureBuf not allocated".into()));
        }
        xedeek_gpu::MiscKernels::new(catalog).capture_aux_slice(
            sink,
            residual_dev,
            aux_addr,
            m,
            self.hidden as i32,
            self.aux_layer_ids.len() as i32,
            slot,
            None,
            &[],
        )?;
        Ok(())
    }
}

/// Outcome of target-side prefix cache lookup/restore (e.g. `PagedKvDevice` L2).
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixRestore {
    /// Cache hit tier (`0`=miss, `1`=L1, `2`=L2, `3`=L3).
    pub cache_tier: i32,
    /// Number of prompt tokens restored into target KV/state.
    pub cached_tokens: usize,
    /// Restoration latency in milliseconds.
    pub restore_ms: f64,
    /// Optional exact greedy next token when the entire prompt hit cache.
    pub exact_next_token: Option<i32>,
}

/// Output returned by [`CausalTarget::generate_custom_speculative`] (EAGLE-3 / embedded MTP).
#[derive(Debug, Clone, Default)]
pub struct CustomSpecOutput {
    /// Generated token IDs (including EOS if reached).
    pub generated: Vec<i32>,
    /// Speculative execution timings and acceptance counters.
    pub stats: SpeculativeStats,
    /// Prefix cache hit tier (`0`=miss, `1`=L1, `2`=L2, `3`=L3).
    pub cache_tier: i32,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: usize,
    /// Prefix restore duration in milliseconds.
    pub restore_ms: f64,
}

/// Default continuous-batching prefill chunk size (tokens per interleaved chunk).
pub const CB_PREFILL_CHUNK_M: usize = 256;

/// Lock-free read-only prefix cache match-length probe.
pub trait PrefixMatchProbe: Send + Sync {
    /// Returns the longest cached prefix length matching `(prompt_ids, multimodal_spans)`.
    fn match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize;
}

/// State at a committed speculative boundary. The sampler owns the RNG cursor, which
/// cannot be reconstructed from token counts after draft and rejection sampling.
pub struct SpecContinuation {
    /// Last committed token ID at the yield boundary.
    pub cur_tok: i32,
    /// Logical token position immediately following `cur_tok`.
    pub cur_pos: usize,
    /// Tokens generated so far prior to yielding.
    pub generated: Vec<i32>,
    /// Recent token penalty window carried across the boundary.
    pub recent: Vec<i32>,
    /// Optional stochastic sampler retaining its PRNG cursor.
    pub sampler: Option<xedeek_runtime::sampler::TokenSampler>,
    /// Decode timing cursor captured at yield.
    pub t_dec: std::time::Instant,
    /// Accumulated speculative decoding telemetry prior to yield.
    pub stats: SpeculativeStats,
    /// Prefix cache hit tier (`0`=miss, `1`=L1, `2`=L2, `3`=L3).
    pub cache_tier: i32,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: usize,
    /// Prefix restoration latency in milliseconds.
    pub restore_ms: f64,
}

/// Outcome of an interruptible `B == 1` custom speculative decode run.
pub enum CustomSpecRunOutcome {
    /// Speculative generation ran to completion or cancellation.
    Finished(CustomSpecOutput),
    /// Speculative generation yielded cleanly on a committed verify boundary for continuous batching.
    Yielded(Box<SpecContinuation>),
}

/// Optional target-external speculative decoder owned by `ManagedCausalEngine` (e.g. Qwen4 MTP).
pub trait CustomSpecRunner<T>: Send + 'static {
    /// Device VRAM consumed by the speculative drafter.
    fn vram_bytes(&self) -> u64;
    /// Returns `true` when this runner supports GPU-masked structured output + Jump-Forward.
    fn supports_structured_output(&self) -> bool {
        false
    }
    /// Runs interruptible speculative generation on Slot `0`.
    fn run_interruptible(
        &mut self,
        target: &mut T,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<CustomSpecRunOutcome, EngineError>;
    /// Runs interruptible speculative generation with an optional [`StructuredOutputMask`].
    fn run_interruptible_constrained(
        &mut self,
        target: &mut T,
        req: &GenerateRequest,
        max_gen: usize,
        mask: Option<StructuredOutputMask>,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<CustomSpecRunOutcome, EngineError> {
        if mask.is_none() {
            return self.run_interruptible(target, req, max_gen, on_batch, should_yield);
        }
        Err(EngineError::Runtime(
            "constrained speculative decoding not supported by this runner".into(),
        ))
    }
}

/// Hardware-backed causal language model target managed by `ManagedCausalEngine`.
pub trait CausalTarget: Send + 'static {
    /// Returns static model and VRAM metadata for `/metrics` and `/v1/models`.
    fn runtime_info(&self) -> ModelRuntimeInfo;
    /// Returns maximum context length in tokens supported by this target.
    fn max_ctx(&self) -> usize {
        self.runtime_info().max_ctx.max(0) as usize
    }
    /// Returns cold model load duration in milliseconds.
    fn load_ms(&self) -> f64;
    /// Drains Level Zero immediate lists so the GPU can enter RC6/gt-c0 idle.
    fn enter_idle(&mut self) -> Result<(), EngineError>;
    /// Resets all sequence state (KV, GDN, SWA, Conv) to position `0`.
    fn reset_state(&mut self) -> Result<(), EngineError>;
    /// Prefills `prompt_ids` starting at `pos_start`, optionally computing logits at the final token.
    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    /// Decodes a single token at `pos`, returning `(argmax_id, optional_fp32_logits)`.
    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;

    /// Attempts to restore up to `max_restore_tokens` of `prompt_ids` from target prefix cache.
    fn try_restore_prefix(
        &mut self,
        _prompt_ids: &[i32],
        _max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        Ok(PrefixRestore::default())
    }
    /// Saves full 64-token prefix blocks for `tokens` into target prefix cache.
    fn save_prefix_checkpoint(&mut self, _tokens: &[i32]) -> Result<(), EngineError> {
        Ok(())
    }
    /// Clears any target-owned prefix caches.
    fn clear_prefix_cache(&mut self) {}
    /// Returns borrowed Target handles for shared `DFlash2Runner::draft_step_ref`.
    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        None
    }
    /// Captures DFlash2 auxiliary states for prompt rows that are already committed.
    /// Targets that defer verification side effects must account for these rows immediately.
    fn prefill_aux_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.verify_batch_topk64(
            tokens,
            pos_start,
            aux_layer_ids,
            true,
            out_topk_vals,
            out_topk_ids,
        )
    }

    /// Runs batched `M=1..=8` speculative verification with optional aux capture and Top-64 logits.
    fn verify_batch_topk64(
        &mut self,
        _tokens: &[i32],
        _pos_start: usize,
        _aux_layer_ids: &[u32],
        _capture_aux: bool,
        _out_topk_vals: &mut [f32],
        _out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        Err(EngineError::Runtime(
            "verify_batch_topk64 not supported".into(),
        ))
    }
    /// Commits `n_valid` verified tokens (`0 <= n_valid <= last_m`), rolling back rejected state.
    fn commit_verify(&mut self, _n_valid: usize) -> Result<(), EngineError> {
        Err(EngineError::Runtime("commit_verify not supported".into()))
    }
    /// Re-entrantly freezes (`true`) or unfreezes (`false`) the target's `L4` sparse working set
    /// across a speculative decoding round.
    fn set_working_set_frozen(&mut self, _frozen: bool) {}
    /// Returns `true` when target owns a custom speculative drafter (EAGLE-3 or embedded MTP).
    fn has_custom_speculative(&self) -> bool {
        false
    }
    /// Returns `true` when target's custom speculative drafter supports [`StructuredOutputMask`].
    fn supports_constrained_custom_speculative(&self) -> bool {
        false
    }
    /// Runs target-owned speculative generation when [`Self::has_custom_speculative`] is `true`.
    fn generate_custom_speculative(
        &mut self,
        _req: &GenerateRequest,
        _max_gen: usize,
        _on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        Ok(None)
    }
    /// Runs target-owned speculative generation with an optional [`StructuredOutputMask`].
    fn generate_custom_speculative_constrained(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        mask: Option<StructuredOutputMask>,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        if mask.is_none() {
            return self.generate_custom_speculative(req, max_gen, on_batch);
        }
        Ok(None)
    }

    /// Maximum concurrent sequence slots supported by this target (`1` = single-stream).
    fn max_batch_size(&self) -> usize {
        1
    }

    /// Returns `true` if `slot` can allocate physical KV pages for `total_tokens`.
    fn can_fit_slot(&self, _slot: usize, _total_tokens: usize) -> bool {
        true
    }

    /// Resets per-sequence state for `slot` without disturbing any other active slot.
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot == 0 {
            self.reset_state()
        } else {
            Err(EngineError::Runtime(
                "multi-slot reset_slot not supported".into(),
            ))
        }
    }

    /// Attempts to restore up to `max_restore_tokens` of `prompt_ids` into `slot`.
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if slot == 0 {
            self.try_restore_prefix(prompt_ids, max_restore_tokens, need_logits)
        } else {
            Ok(PrefixRestore::default())
        }
    }

    /// Saves full 64-token prefix blocks from `slot` into target prefix cache.
    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if slot == 0 {
            self.save_prefix_checkpoint(tokens)
        } else {
            Ok(())
        }
    }

    /// Prefills a single chunk of `chunk_ids` into `slot` starting at `pos_start`.
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if slot == 0 {
            self.prefill(chunk_ids, pos_start, compute_last, want_logits)
        } else {
            Err(EngineError::Runtime(
                "multi-slot prefill_chunk_slot not supported".into(),
            ))
        }
    }

    /// Prefills `chunk_ids` into `slot` starting at `pos_start`, skipping `lm_head` on interior
    /// tokens and computing GPU-masked Top-64 logits only on the final token (`chunk_ids.last()`).
    ///
    /// Returns `Ok(true)` when executed via GPU Top-64, or `Ok(false)` to fall back to
    /// `prefill_chunk_slot(..., true, true)` + CPU masking.
    fn prefill_chunk_slot_masked_topk64(
        &mut self,
        _slot: usize,
        _chunk_ids: &[i32],
        _pos_start: usize,
        _prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        _out_topk_vals: &mut [f32],
        _out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Attaches per-slot multimodal embeddings and M-RoPE geometry for `slot`.
    /// Passing an empty `inputs` vector clears any active multimodal state on `slot`.
    fn set_multimodal_inputs_slot(
        &mut self,
        _slot: usize,
        _prompt_len: usize,
        _max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        if inputs.is_empty() {
            Ok(())
        } else {
            Err(EngineError::InvalidInput(
                "multimodal inputs are not supported by this target".into(),
            ))
        }
    }

    /// Runs a calibrated per-op GPU hardware timestamp waterfall across warm `M=1` decode
    /// (`batch_m == 1`) or `M=2..=8` speculative verify (`batch_m > 1`) steps.
    fn profile_decode_ops(
        &mut self,
        _prompt_ids: &[i32],
        _batch_m: usize,
        _warmup_steps: usize,
        _measure_steps: usize,
        _measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        Ok(None)
    }

    /// Decodes a single token at `pos` with an optional GPU-fused logit bitmask (`prepare_mask`
    /// runs after trunk + LM-head submission). Returns `Ok(false)` to fall back to full logits.
    fn decode_one_masked_topk64(
        &mut self,
        _token_id: i32,
        _pos: usize,
        _prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        _out_topk_vals: &mut [f32],
        _out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Executes one batched decode step (`M = slots.len() <= MAX_VERIFY_M`) across distinct active
    /// slots, writing Top-64 logits and token IDs per slot into `out_topk_vals` / `out_topk_ids`.
    fn decode_batch_topk64(
        &mut self,
        _slots: &[usize],
        _tokens: &[i32],
        _positions: &[usize],
        _out_topk_vals: &mut [f32],
        _out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        Err(EngineError::Runtime(
            "decode_batch_topk64 not supported".into(),
        ))
    }

    /// Executes one batched decode step (`M <= MAX_VERIFY_M`) with an optional GPU logit bitmask.
    fn decode_batch_topk64_masked(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        _prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.decode_batch_topk64(slots, tokens, positions, out_topk_vals, out_topk_ids)
    }

    /// Optional lock-free read-only prefix cache probe.
    fn prefix_cache_probe(&self) -> Option<Arc<dyn PrefixMatchProbe>> {
        None
    }
    /// Max tokens per continuous-batching prefill chunk.
    fn max_prefill_chunk_m(&self) -> usize {
        CB_PREFILL_CHUNK_M
    }
    /// Idle-slot prefill chunk size for single-slot batches.
    fn idle_prefill_chunk_m(&self) -> usize {
        CB_PREFILL_CHUNK_M
    }
    /// Whether `SlotPool` saves mid-prefill checkpoints.
    fn save_mid_prefill_checkpoints(&self) -> bool {
        true
    }
    /// Computes optional custom prompt prefix checkpoint offsets after `cached_tokens` (`None` = default).
    fn prefill_checkpoints(
        &self,
        _prompt_ids: &[i32],
        _cached_tokens: usize,
        _multimodal_spans: &[MultimodalSpanKey],
        _plan: &PromptCachePlan,
    ) -> Option<Vec<usize>> {
        None
    }
    /// Restores prefix cache into `slot` with multimodal span keys.
    fn try_restore_prefix_slot_with_spans(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
        max_restore_tokens: usize,
        need_logits: bool,
        _allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_prefix_slot(slot, prompt_ids, max_restore_tokens, need_logits)
    }
    /// Saves a prefix checkpoint for `slot` with multimodal span keys.
    fn save_prefix_checkpoint_slot_with_spans(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
        _next_tok: Option<i32>,
        _cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_slot(slot, prompt_ids)
    }
    /// Records L1-resident prompt + generated tokens after Slot `0` finishes.
    fn record_l1_resident(
        &mut self,
        _prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
        _generated: &[i32],
        _next_argmax: Option<i32>,
    ) {
    }
    /// Records a completed prompt into recent-prompt LCP history.
    fn record_recent_prompt(
        &mut self,
        _prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
    ) {
    }
    /// Invalidates L1 prefix residency tracking.
    fn invalidate_l1(&mut self) {}
    /// Optional single-slot greedy decode fast path.
    fn decode_single_slot_greedy(
        &mut self,
        _slot: usize,
        _tok_id: i32,
        _pos: usize,
    ) -> Result<Option<i32>, EngineError> {
        Ok(None)
    }
    /// Starts single-request telemetry window.
    fn begin_request_metrics(&mut self) {}
    /// Flushes single-request telemetry into `metrics`.
    fn finish_request_metrics(&mut self, _metrics: &mut GenMetrics, _prompt_len: usize) {}
    /// Records prefill completion telemetry.
    fn on_prefill_done(&mut self, _cached_tokens: usize, _new_tokens: usize) {}
    /// Records first-token emission telemetry.
    fn on_first_token(&mut self) {}
    /// Records decode step emission telemetry.
    fn on_step_emitted(&mut self) {}
    /// Allocates per-slot telemetry tracker.
    fn begin_slot_metrics(&mut self, _slot: usize) {}
    /// Marks first token emitted on `slot`.
    fn mark_slot_first_token(&mut self, _slot: usize, _cached_tokens: usize, _new_tokens: usize) {}
    /// Marks decode step emitted on `slot`.
    fn mark_slot_step_emitted(&mut self, _slot: usize) {}
    /// Flushes `slot` telemetry into `metrics`.
    fn finish_slot_metrics(&mut self, _slot: usize, _metrics: &mut GenMetrics, _new_toks: usize) {}
    /// Discards `slot` telemetry on cancellation/error.
    fn discard_slot_metrics(&mut self, _slot: usize) {}
    /// Post-step maintenance hook (e.g. `XDHOT02` checkpointing).
    fn on_batch_step_done(&mut self) {}
}

/// Generic per-op GPU timestamp profiling driver shared by all [`CausalTarget`] runners.
#[expect(
    clippy::too_many_arguments,
    reason = "profiling driver parameters shared across M=1 decode and M=2..=8 verify"
)]
pub(crate) fn profile_causal_target_ops_with<T: CausalTarget, C>(
    target: &mut T,
    ctx: &mut C,
    prompt_ids: &[i32],
    batch_m: usize,
    warmup_steps: usize,
    measure_steps: usize,
    measured_d2d_bw_gb_s: f64,
    runtime_of: impl Fn(&mut T) -> &mut L0Runtime + Copy,
    compute_bytes: impl FnOnce(&T, usize) -> [u64; NUM_OP_CLASSES],
    mut run_verify: impl FnMut(
        &mut T,
        &mut C,
        &[i32],
        usize,
        &mut [f32],
        &mut [i32],
    ) -> Result<(), EngineError>,
    mut commit_verify: impl FnMut(&mut T, &mut C, usize) -> Result<(), EngineError>,
) -> Result<OpProfileReport, EngineError> {
    if prompt_ids.is_empty() {
        return Err(EngineError::InvalidInput(
            "profile_decode_ops requires non-empty prompt_ids".into(),
        ));
    }
    if !(1..=MAX_VERIFY_M).contains(&batch_m) {
        return Err(EngineError::InvalidInput(format!(
            "profile_decode_ops requires batch_m in 1..={MAX_VERIFY_M}, got {batch_m}"
        )));
    }
    target.reset_state()?;
    let (first_tok, _) = target.prefill(prompt_ids, 0, true, false)?;
    let s = measure_steps.max(1);
    let mut state = (first_tok, prompt_ids.len());
    let mut topk_vals = vec![0.0f32; batch_m * LM_VERIFY_TOPK];
    let mut topk_ids = vec![0i32; batch_m * LM_VERIFY_TOPK];
    let mut batch_toks = [0i32; MAX_VERIFY_M];
    run_op_profile_loop(
        target,
        &mut state,
        [batch_m, warmup_steps, s, prompt_ids.len()],
        measured_d2d_bw_gb_s,
        runtime_of,
        |t, &(_, pos)| compute_bytes(t, pos + (s * batch_m) / 2),
        |t, (tok, pos), out| {
            if batch_m == 1 {
                let t0 = std::time::Instant::now();
                let (next, _) = t.decode_one(*tok, *pos, false)?;
                record_sample(runtime_of(t), t0, out)?;
                (*tok, *pos) = (next, *pos + 1);
                return Ok(());
            }
            batch_toks[0] = *tok;
            for (j, slot) in batch_toks[1..batch_m].iter_mut().enumerate() {
                *slot = prompt_ids[(*pos + j + 1) % prompt_ids.len()];
            }
            let t0 = std::time::Instant::now();
            run_verify(
                t,
                ctx,
                &batch_toks[..batch_m],
                *pos,
                &mut topk_vals,
                &mut topk_ids,
            )?;
            record_sample(runtime_of(t), t0, out)?;
            commit_verify(t, ctx, batch_m)?;
            let next = topk_ids[(batch_m - 1) * crate::lm_head::LM_VERIFY_TOPK];
            (*tok, *pos) = (next, *pos + batch_m);
            Ok(())
        },
    )
}

/// Default [`CausalTarget`] per-op GPU timestamp profiling driver using `decode_one` / `verify_batch_topk64`.
#[expect(
    clippy::too_many_arguments,
    reason = "profiling driver parameters shared across M=1 decode and M=2..=8 verify"
)]
pub(crate) fn profile_causal_target_ops<T: CausalTarget>(
    target: &mut T,
    prompt_ids: &[i32],
    batch_m: usize,
    warmup_steps: usize,
    measure_steps: usize,
    measured_d2d_bw_gb_s: f64,
    runtime_of: impl Fn(&mut T) -> &mut L0Runtime + Copy,
    compute_bytes: impl FnOnce(&T, usize) -> [u64; NUM_OP_CLASSES],
) -> Result<OpProfileReport, EngineError> {
    profile_causal_target_ops_with(
        target,
        &mut (),
        prompt_ids,
        batch_m,
        warmup_steps,
        measure_steps,
        measured_d2d_bw_gb_s,
        runtime_of,
        compute_bytes,
        |t, (), b, p, v, i| t.verify_batch_topk64(b, p, &[], false, v, i).map(|_| ()),
        |t, (), m| t.commit_verify(m),
    )
}

/// Returns `true` when `sampling` requires full-vocabulary CPU logits (`logprobs` or `logit_bias`).
/// Structured-output constraints use GPU-fused bitmask Top-64 and do not require full logits.
#[must_use]
pub fn requires_full_logits(sampling: &SamplingParams) -> bool {
    sampling.logprobs.is_some() || !sampling.logit_bias.is_empty()
}

/// Per-engine cache holding vocabulary byte pieces and a lazily built [`StructuredOutputFactory`]
/// keyed by `eos_id` so `json_object` and `json_schema` requests avoid rebuilding the `TokTrie`.
#[derive(Default)]
pub(crate) struct StructuredOutputCache {
    vocab_pieces: Option<Arc<Vec<Vec<u8>>>>,
    encoder: Option<CanonicalByteEncoder>,
    cached_factory: Option<(Option<u32>, Arc<StructuredOutputFactory>)>,
}

impl StructuredOutputCache {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            vocab_pieces: None,
            encoder: None,
            cached_factory: None,
        }
    }

    pub(crate) fn set_vocab_with_encoder(
        &mut self,
        vocab: Arc<Vec<Vec<u8>>>,
        encoder: Option<CanonicalByteEncoder>,
    ) {
        self.vocab_pieces = Some(vocab);
        self.encoder = encoder;
        self.cached_factory = None;
    }

    pub(crate) fn create_mask(
        &mut self,
        mode: &ResponseFormatMode,
        eos_id: i32,
    ) -> Result<Option<StructuredOutputMask>, EngineError> {
        if !mode.is_constrained() {
            return Ok(None);
        }
        let Some(ref vocab) = self.vocab_pieces else {
            return Ok(None);
        };
        let eos = u32::try_from(eos_id).ok();
        let needs_rebuild =
            !matches!(self.cached_factory, Some((cached_eos, _)) if cached_eos == eos);
        if needs_rebuild {
            let factory = StructuredOutputFactory::new_with_encoder(
                vocab.as_slice(),
                eos,
                self.encoder.clone(),
            )
            .map_err(|err| EngineError::InvalidInput(err.to_string()))?;
            self.cached_factory = Some((eos, Arc::new(factory)));
        }
        let (_, ref factory) = self.cached_factory.as_ref().ok_or_else(|| {
            EngineError::Runtime("structured output factory missing after init".into())
        })?;
        factory
            .create_mask(mode)
            .map_err(|err| EngineError::InvalidInput(err.to_string()))
    }
}

/// Samples a token from GPU-masked Top-64 candidates, falling back safely to the first allowed
/// mask token or `eos_id` when all Top-64 candidate IDs are `-1` (`popcount == 0` / NaN).
pub(crate) fn sample_masked_topk_with_fallback(
    sampler: &mut TokenSampler,
    mask: Option<&StructuredOutputMask>,
    eos_id: i32,
    topk_vals: &[f32],
    topk_ids: &[i32],
    recent_tokens: &[i32],
) -> i32 {
    if topk_ids.iter().any(|&id| id >= 0) {
        sampler.sample_from_topk(topk_vals, topk_ids, recent_tokens)
    } else {
        mask.and_then(StructuredOutputMask::first_allowed_token)
            .map_or_else(|| eos_id.max(0), |id| id as i32)
    }
}

/// Stateful per-request CPU sampler combining optional `llguidance`-backed `json_object` /
/// `json_schema` / Lark grammar masking, [`TokenSampler`], and numerically stable [`TokenLogprob`]
/// extraction.
pub struct ConstrainedSampler {
    sampler: TokenSampler,
    mask: Option<StructuredOutputMask>,
    pending_advance: Option<u32>,
    logprobs_top_k: Option<usize>,
    eos_id: i32,
}

impl ConstrainedSampler {
    /// Creates a [`ConstrainedSampler`] from an explicit optional [`StructuredOutputMask`].
    #[must_use]
    pub fn new(sampling: SamplingParams, mask: Option<StructuredOutputMask>, eos_id: i32) -> Self {
        let logprobs_top_k = sampling.logprobs.map(usize::from);
        Self {
            sampler: TokenSampler::new(sampling),
            mask,
            pending_advance: None,
            logprobs_top_k,
            eos_id,
        }
    }

    /// Creates a [`ConstrainedSampler`] reusing the engine's cached [`StructuredOutputFactory`]
    /// (zero per-request `TokTrie` rebuilds) and surfacing invalid-schema errors cleanly.
    pub(crate) fn from_cache(
        sampling: SamplingParams,
        cache: &mut StructuredOutputCache,
        eos_id: i32,
    ) -> Result<Self, EngineError> {
        let mask = cache.create_mask(&sampling.response_format, eos_id)?;
        Ok(Self::new(sampling, mask, eos_id))
    }

    /// Returns `true` when a [`StructuredOutputMask`] is attached to this sampler.
    #[must_use]
    pub const fn has_mask(&self) -> bool {
        self.mask.is_some()
    }

    /// Flushes any deferred `advance_token` call into the underlying [`StructuredOutputMask`].
    pub fn flush_pending(&mut self) {
        if let (Some(tok), Some(mask)) = (self.pending_advance.take(), self.mask.as_mut()) {
            let _ = mask.advance_token(tok);
        }
    }

    fn record_sampled_token(&mut self, tok: i32) {
        let Some(mask) = self.mask.as_mut() else {
            return;
        };
        let id = tok.max(0) as u32;
        if self.eos_id >= 0 {
            self.pending_advance = Some(id);
        } else {
            let _ = mask.advance_token(id);
        }
    }

    /// Flushes pending grammar transitions and returns the active bitmask slice, if constrained.
    pub fn active_bitmask_u32(&mut self) -> Option<&[u32]> {
        self.flush_pending();
        self.mask
            .as_ref()
            .and_then(StructuredOutputMask::bitmask_u32)
    }

    /// Flushes pending grammar transitions and copies the active bitmask row into `dst`.
    pub fn prepare_bitmask_row(&mut self, dst: &mut Vec<u32>) -> Option<usize> {
        let row = self.active_bitmask_u32()?;
        dst.clear();
        dst.extend_from_slice(row);
        Some(row.len())
    }

    /// Masks `logits` under the active structured-output grammar (if any), samples the next token
    /// ID, extracts optional [`TokenLogprob`] over the post-mask/post-penalty logits, and advances
    /// the grammar.
    pub fn sample_with_logprob(
        &mut self,
        logits: &mut [f32],
        recent_tokens: &[i32],
    ) -> (i32, Option<TokenLogprob>) {
        self.flush_pending();
        if let Some(ref mask) = self.mask {
            mask.mask_logits(logits);
        }
        let tok = self.sampler.sample(logits, recent_tokens);
        let lp = self
            .logprobs_top_k
            .map(|k| compute_token_logprob(logits, tok.max(0) as u32, k));
        self.record_sampled_token(tok);
        (tok, lp)
    }

    /// Samples from GPU-masked Top-64 candidates, falling back safely if all IDs are `-1`.
    pub fn sample_from_masked_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> i32 {
        self.flush_pending();
        let tok = sample_masked_topk_with_fallback(
            &mut self.sampler,
            self.mask.as_ref(),
            self.eos_id,
            topk_vals,
            topk_ids,
            recent_tokens,
        );
        self.record_sampled_token(tok);
        tok
    }

    /// Returns `true` when structured-output grammar masking has reached its terminal state.
    #[must_use]
    pub fn is_grammar_complete(&self) -> bool {
        self.mask
            .as_ref()
            .is_some_and(StructuredOutputMask::is_complete)
    }

    /// Flushes any pending grammar advance and returns mutable access to the mask plus `eos_id`.
    pub(crate) fn flush_mask_mut(&mut self) -> (Option<&mut StructuredOutputMask>, i32) {
        self.flush_pending();
        (self.mask.as_mut(), self.eos_id)
    }

    /// Builds a [`TokenBatch`] carrying a single sampled token and its optional [`TokenLogprob`].
    #[must_use]
    pub fn single_batch(tok: i32, lp: Option<TokenLogprob>) -> TokenBatch {
        match lp {
            Some(entry) => TokenBatch {
                tokens: vec![tok],
                logprobs: vec![entry],
            },
            None => TokenBatch::from_tokens(vec![tok]),
        }
    }
}

/// Per-expert byte lengths for packed gate+up and down projections shared across MoE loaders.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ExpertByteLens {
    pub(crate) gu_qw: usize,
    pub(crate) gu_sc: usize,
    pub(crate) dn_qw: usize,
    pub(crate) dn_sc: usize,
}

impl ExpertByteLens {
    /// Computes per-expert packed byte lengths `(gu_qw, gu_sc, dn_qw, dn_sc)` for `(hidden, inter)`.
    #[must_use]
    pub(crate) fn compute(
        gu_quant: ExpertQuant,
        dn_quant: ExpertQuant,
        hidden: usize,
        inter: usize,
    ) -> Self {
        Self {
            gu_qw: gu_quant.qweight_u32_count(2 * inter, hidden) * 4,
            gu_sc: gu_quant.scale_bytes(2 * inter, hidden),
            dn_qw: dn_quant.qweight_u32_count(hidden, inter) * 4,
            dn_sc: dn_quant.scale_bytes(hidden, inter),
        }
    }

    /// Computes per-expert packed byte lengths `(w1_qw, w1_sc, w2_qw, w2_sc)` for non-gated MoE (`[inter, hidden]`).
    #[must_use]
    pub(crate) fn compute_non_gated(
        up_quant: ExpertQuant,
        dn_quant: ExpertQuant,
        hidden: usize,
        inter: usize,
    ) -> Self {
        Self {
            gu_qw: up_quant.qweight_u32_count(inter, hidden) * 4,
            gu_sc: up_quant.scale_bytes(inter, hidden),
            dn_qw: dn_quant.qweight_u32_count(hidden, inter) * 4,
            dn_sc: dn_quant.scale_bytes(hidden, inter),
        }
    }

    /// Dispatches [`Self::compute`] (gated `2 * inter`) vs [`Self::compute_non_gated`] (`inter`).
    #[must_use]
    pub(crate) fn compute_with_gated(
        gu_quant: ExpertQuant,
        dn_quant: ExpertQuant,
        hidden: usize,
        inter: usize,
        gated: bool,
    ) -> Self {
        if gated {
            Self::compute(gu_quant, dn_quant, hidden, inter)
        } else {
            Self::compute_non_gated(gu_quant, dn_quant, hidden, inter)
        }
    }

    #[must_use]
    pub(crate) const fn total_bytes(self) -> usize {
        self.gu_qw + self.gu_sc + self.dn_qw + self.dn_sc
    }

    #[must_use]
    pub(crate) const fn gu_bytes(self) -> usize {
        self.gu_qw + self.gu_sc
    }

    #[must_use]
    pub(crate) const fn dn_bytes(self) -> usize {
        self.dn_qw + self.dn_sc
    }

    #[must_use]
    pub(crate) const fn as_bytes_array(self) -> [usize; 4] {
        [self.gu_qw, self.gu_sc, self.dn_qw, self.dn_sc]
    }

    #[must_use]
    pub(crate) const fn gu_qw_u32(self) -> usize {
        self.gu_qw / 4
    }

    #[must_use]
    pub(crate) const fn dn_qw_u32(self) -> usize {
        self.dn_qw / 4
    }

    #[must_use]
    pub(crate) const fn gu_sc_f16(self) -> usize {
        self.gu_sc / 2
    }

    #[must_use]
    pub(crate) const fn dn_sc_f16(self) -> usize {
        self.dn_sc / 2
    }
}

/// The caller owns a bounded stream. Cancel only this request on overflow so one
/// stalled consumer cannot park the shared GPU thread or silently miss tokens.
pub(crate) fn send_stream_event(
    tx: &mpsc::Sender<TokenBatch>,
    ev: TokenBatch,
    cancel: &CancellationToken,
) -> bool {
    if cancel.is_cancelled() {
        return false;
    }
    match tx.try_send(ev) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Closed(_)) => false,
        Err(mpsc::error::TrySendError::Full(_)) => {
            cancel.cancel();
            false
        }
    }
}

/// Copies speculative execution stats from [`CustomSpecOutput`] into [`GenMetrics`].
pub(crate) fn fill_custom_spec(metrics: &mut GenMetrics, out: CustomSpecOutput) {
    metrics.generated = out.generated;
    metrics.cache_tier = out.cache_tier;
    metrics.cached_tokens = out.cached_tokens as i32;
    metrics.prefix_restore_ms = out.restore_ms;
    metrics.prefill_ms = out.stats.prefill_ms;
    metrics.decode_ms = out.stats.decode_ms;
    metrics.draft_ms = out.stats.draft_ms;
    metrics.k_hist = out.stats.k_choice_counts;
    metrics.cancelled = out.stats.cancelled;
    metrics.verify_rounds = out.stats.verify_rounds;
    metrics.spec_proposed_tokens = out.stats.total_draft_proposed as u64;
    metrics.spec_accepted_tokens = out.stats.total_draft_accepted as u64;
    if out.stats.total_draft_proposed > 0 {
        metrics.accept_rate =
            (out.stats.total_draft_accepted as f64) / (out.stats.total_draft_proposed as f64);
    }
    if out.stats.verify_rounds > 0 {
        let r = out.stats.verify_rounds as f64;
        metrics.avg_k = (out.stats.total_draft_proposed as f64) / r;
        metrics.tokens_per_step = (out.stats.total_emitted as f64) / r;
        metrics.ms_per_step = out.stats.decode_ms / r;
    }
    metrics.tok_s = crate::compute_decode_tok_s(metrics.generated.len(), out.stats.decode_ms);
}

/// Bounds-checked, anti-aliased RMSNorm (`out = rmsnorm(x, w, eps)`) borrowing disjoint
/// `x`/`out` slices from `ws_arena` and read-only weights `w` from `weight_arena`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors MiscKernels::rmsnorm with owning arenas"
)]
pub(crate) fn rmsnorm_f16_typed<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    weight_arena: &DeviceArena,
    x: DevSlice,
    w: DevSlice,
    out: DevSlice,
    m: i32,
    hidden: i32,
    eps: f32,
) -> Result<(), EngineError> {
    let elems = (m as usize) * (hidden as usize);
    let mut scope = ws_arena.disjoint_scope();
    let x_buf = x.borrow_ref::<u16>(&mut scope, elems)?;
    let out_buf = out.borrow_mut::<u16>(&mut scope, elems)?;
    let w_buf = w.as_typed_ref::<f32>(weight_arena, hidden as usize)?;
    xedeek_gpu::MiscKernels::new(catalog)
        .rmsnorm(sink, x_buf, w_buf, out_buf, m, hidden, eps, None, &[])
        .map_err(EngineError::from)
}

/// Returns the matching `xedeek-cpu` [`MoeWeightFormat`] for `W3A16G64`/`W4A16G128`/`W4A16G32Asym`
/// (`None` for `Nvfp4G16`/`Mxfp4G32`, which use dedicated FP4 CPU backends).
#[inline]
#[must_use]
pub(crate) const fn expert_quant_cpu_moe_fmt(quant: ExpertQuant) -> Option<MoeWeightFormat> {
    match quant {
        ExpertQuant::W3A16G64 => Some(MoeWeightFormat::W3A16G64),
        ExpertQuant::W4A16G128 => Some(MoeWeightFormat::W4A16G128),
        ExpertQuant::W4A16G32Asym => Some(MoeWeightFormat::W4A16G32Asym),
        ExpertQuant::Iq4Xs => Some(MoeWeightFormat::Iq4Xs),
        ExpertQuant::Q3K => Some(MoeWeightFormat::Q3K),
        ExpertQuant::Iq3Xxs => Some(MoeWeightFormat::Iq3Xxs),
        ExpertQuant::Iq3S => Some(MoeWeightFormat::Iq3S),
        ExpertQuant::Q2K => Some(MoeWeightFormat::Q2K),
        ExpertQuant::Q2_0 => Some(MoeWeightFormat::Q2_0),
        ExpertQuant::Iq2Xxs => Some(MoeWeightFormat::Iq2Xxs),
        ExpertQuant::Iq2Xs => Some(MoeWeightFormat::Iq2Xs),
        ExpertQuant::Iq2S => Some(MoeWeightFormat::Iq2S),
        ExpertQuant::Nvfp4G16 | ExpertQuant::Mxfp4G32 => None,
    }
}

/// Unpacks a [`xedeek_model_io::PackedExpertBank`] into `(qw, f16_sc, byte_sc, nvfp4_global_scales)`.
pub(crate) fn split_expert_bank(
    bank: xedeek_model_io::PackedExpertBank,
) -> (Vec<u32>, Vec<u16>, Vec<u8>, Vec<f32>) {
    match bank {
        xedeek_model_io::PackedExpertBank::W4a16 { qw, sc, .. }
        | xedeek_model_io::PackedExpertBank::W4a16G32Asym { qw, sc, .. }
        | xedeek_model_io::PackedExpertBank::W3a16 { qw, sc, .. } => {
            (qw, sc, Vec::new(), Vec::new())
        }
        xedeek_model_io::PackedExpertBank::Nvfp4 {
            qw,
            sc,
            global_scales,
            ..
        } => (qw, Vec::new(), sc, global_scales),
        xedeek_model_io::PackedExpertBank::Mxfp8 { qw, sc, .. }
        | xedeek_model_io::PackedExpertBank::LowBit { qw, sc, .. } => {
            (qw, Vec::new(), sc, Vec::new())
        }
    }
}

/// Static device index sequence `[0i32, 1, 2, ..., max_m]` (`(max_m + 1) * 4` bytes)
/// enabling zero-H2D-copy NVFP4 dense Gate+Up SwiGLU dispatch on any [`ComputeSink`].
pub(crate) struct DenseNvfp4SeqBuf {
    buf: DeviceBuffer,
    max_m: usize,
}

impl DenseNvfp4SeqBuf {
    /// Allocates and initializes `[0, 1, ..., max_m]` on device.
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        max_m: usize,
    ) -> Result<Self, EngineError> {
        let len = max_m.max(1) + 1;
        let mut bytes = Vec::with_capacity(len * 4);
        for i in 0..len {
            bytes.extend_from_slice(&(i as i32).to_le_bytes());
        }
        let mut buf = DeviceBuffer::alloc_aligned(ctx, bytes.len())?;
        let mut stage = PinnedHostBuffer::alloc_aligned(ctx, bytes.len())?;
        stage.write_bytes(&bytes)?;
        list.copy_h2d(&mut buf, &stage, bytes.len(), None, &[])?;
        list.synchronize()?;
        Ok(Self {
            buf,
            max_m: max_m.max(1),
        })
    }

    /// Device address of `0i32` and the contiguous `[0, 1, ..., m - 1]` sequence.
    #[inline]
    #[must_use]
    pub(crate) fn seq_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    /// Device address of scalar `m as i32` (`m <= max_m`).
    #[inline]
    pub(crate) fn count_addr(&self, m: usize) -> L0Result<u64> {
        if m > self.max_m {
            return Err(L0Error::InvalidArgument(format!(
                "DenseNvfp4SeqBuf m={m} exceeds max_m={}",
                self.max_m
            )));
        }
        Ok(self.buf.device_addr() + (m as u64) * 4)
    }

    /// Device VRAM bytes consumed.
    #[inline]
    #[must_use]
    pub(crate) fn vram_bytes(&self) -> u64 {
        self.buf.len() as u64
    }
}

/// Returns `true` when all three Q/K/V global scales are bit-identical.
#[inline]
#[must_use]
pub(crate) fn qkv_scales_equal(gs: [f32; 3]) -> bool {
    gs[0].to_bits() == gs[1].to_bits() && gs[0].to_bits() == gs[2].to_bits()
}

/// Computes the byte offsets `(k_qw, v_qw, k_sc, v_sc)` for packed Q/K/V slices inside a
/// concatenated `NVFP4_G16` QKV weight matrix of shape `[q_dim + 2*kv_dim, hidden]`.
#[inline]
#[must_use]
pub(crate) const fn nvfp4_qkv_part_byte_offsets(
    q_dim: usize,
    kv_dim: usize,
    hidden: usize,
) -> (u64, u64, u64, u64) {
    let q_qw = (Nvfp4G16Spec::qweight_u32_count(q_dim, hidden) * 4) as u64;
    let k_qw = (Nvfp4G16Spec::qweight_u32_count(kv_dim, hidden) * 4) as u64;
    let q_sc = Nvfp4G16Spec::scale_u8_count(q_dim, hidden) as u64;
    let k_sc = Nvfp4G16Spec::scale_u8_count(kv_dim, hidden) as u64;
    (q_qw, q_qw + k_qw, q_sc, q_sc + k_sc)
}

/// Shared greedy parity decode loop returning `(generated_ids, decode_ms)`.
pub(crate) fn run_greedy_decode_steps(
    prompt_len: usize,
    first_tok: i32,
    gen_steps: usize,
    mut decode_step: impl FnMut(i32, usize) -> Result<i32, EngineError>,
) -> Result<(Vec<i32>, f64), EngineError> {
    let mut generated_ids = Vec::with_capacity(gen_steps);
    let t_dec = std::time::Instant::now();
    if gen_steps > 0 {
        let mut cur_tok = first_tok;
        generated_ids.push(cur_tok);
        let mut pos = prompt_len;
        while generated_ids.len() < gen_steps {
            let next_tok = decode_step(cur_tok, pos)?;
            generated_ids.push(next_tok);
            cur_tok = next_tok;
            pos += 1;
        }
    }
    Ok((generated_ids, t_dec.elapsed().as_secs_f64() * 1000.0))
}

/// Allocates a device buffer and synchronously uploads `bytes` via a pinned staging buffer.
pub(crate) fn upload_buf(
    ctx: &L0Context,
    list: &mut ImmediateList,
    bytes: &[u8],
) -> Result<DeviceBuffer, EngineError> {
    let mut dev = DeviceBuffer::alloc_aligned(ctx, bytes.len())?;
    let mut stage = PinnedHostBuffer::alloc_aligned(ctx, bytes.len())?;
    stage.write_bytes(bytes)?;
    list.copy_h2d(&mut dev, &stage, bytes.len(), None, &[])?;
    list.synchronize()?;
    Ok(dev)
}

#[cfg(test)]
#[path = "causal_target_tests.rs"]
mod nvfp4_meta_tests;
