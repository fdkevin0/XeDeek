//! Shared sparse KV working-set management: double-buffered `L4` staggered banks,
//! `[-1..+4]` cross-boundary span expansion & coalescing, Pinned-Clock VRAM slot cache,
//! Host-USM LRU slot allocator, and paged host KV gather routines.

use xedeek_cpu_moe::dc_box::DC_BOX_BLOCK_TOKENS;
use xedeek_cpu_moe::ApstKeepaliveConfig;

use crate::kv::cold_store::{ColdBlockKey, ColdBlockRequest, PreIoReadPlan};
use crate::kv::{KvError, KV_PAGE_TOKENS};
use crate::EngineError;
use EngineError::SparseSlotCache as CacheErr;

/// Default `L0` initial sink token count always retained hot (`16`).
pub const DEFAULT_L4_SINK_TOKENS: usize = 16;
/// Default `L1_hot` trailing local window token count always retained hot (`512`).
pub const DEFAULT_L4_LOCAL_WINDOW_TOKENS: usize = 512;
/// Minimum valid staggered working-set refresh cadence in decode steps (`16`).
pub const MIN_L4_REFRESH_INTERVAL: usize = 16;
/// Maximum valid staggered working-set refresh cadence in decode steps (`32`).
pub const MAX_L4_REFRESH_INTERVAL: usize = 32;
/// Default staggered working-set refresh cadence in decode steps (`16`).
pub const DEFAULT_L4_REFRESH_INTERVAL: usize = 16;
/// Default left token expansion (`-1`) across `B=16` sub-box and `64`-token page boundaries.
pub const DEFAULT_L4_EXPAND_BEFORE: usize = 1;
/// Default right token expansion (`+4`) across `B=16` sub-box and `64`-token page boundaries.
pub const DEFAULT_L4_EXPAND_AFTER: usize = 4;

/// Configuration for the generic `L0`/`L1_hot`/`L4` staggered double-buffered working set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L4WorkingSetConfig {
    /// Initial `L0` sink token count pinned hot (default `16`).
    pub sink_tokens: usize,
    /// Trailing `L1_hot` local window token count pinned hot (default `512`).
    pub local_window_tokens: usize,
    /// Staggered per-layer working-set refresh cadence in decode steps (`16..=32`, default `16`).
    pub refresh_interval: usize,
    /// Tokens expanded before each selected span (`-1` default).
    pub expand_before: usize,
    /// Tokens expanded after each selected span (`+4` default).
    pub expand_after: usize,
    /// Optional NVMe APST keepalive configuration (disabled by default).
    pub apst_keepalive: ApstKeepaliveConfig,
}

impl Default for L4WorkingSetConfig {
    fn default() -> Self {
        Self {
            sink_tokens: DEFAULT_L4_SINK_TOKENS,
            local_window_tokens: DEFAULT_L4_LOCAL_WINDOW_TOKENS,
            refresh_interval: DEFAULT_L4_REFRESH_INTERVAL,
            expand_before: DEFAULT_L4_EXPAND_BEFORE,
            expand_after: DEFAULT_L4_EXPAND_AFTER,
            apst_keepalive: ApstKeepaliveConfig::default(),
        }
    }
}

impl L4WorkingSetConfig {
    /// Validates working-set invariants (`refresh_interval in 16..=32`, `local_window_tokens > 0`).
    pub fn validate(&self) -> Result<(), KvError> {
        if !(MIN_L4_REFRESH_INTERVAL..=MAX_L4_REFRESH_INTERVAL).contains(&self.refresh_interval) {
            return Err(KvError::InvalidPlan(
                "L4WorkingSetConfig refresh_interval must be in 16..=32",
            ));
        }
        if self.local_window_tokens == 0 {
            return Err(KvError::InvalidPlan(
                "L4WorkingSetConfig local_window_tokens must be > 0",
            ));
        }
        Ok(())
    }

    /// Number of leading `64`-token pages covering the `L0` sink region `[0..sink_tokens)`.
    #[must_use]
    pub const fn sink_pages(&self) -> usize {
        self.sink_tokens.div_ceil(KV_PAGE_TOKENS)
    }

    /// First `64`-token page index covered by the `L1_hot` trailing local window.
    #[must_use]
    pub const fn local_window_start_page(&self, total_tokens: usize) -> usize {
        total_tokens.saturating_sub(self.local_window_tokens) / KV_PAGE_TOKENS
    }

    /// Returns `true` if logical `page_id` overlaps `L0` sink or `L1_hot` local window.
    #[must_use]
    pub const fn is_hot_page(&self, page_id: usize, total_tokens: usize) -> bool {
        if total_tokens == 0 || page_id >= total_tokens.div_ceil(KV_PAGE_TOKENS) {
            return false;
        }
        page_id < self.sink_pages() || page_id >= self.local_window_start_page(total_tokens)
    }
}

/// Half-open token span `[start, end)` fed into [`expand_and_coalesce_spans`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan {
    /// Inclusive start token index.
    pub start: usize,
    /// Exclusive end token index.
    pub end: usize,
}

impl TokenSpan {
    /// Constructs a single-token span `[pos, pos + 1)`.
    #[must_use]
    pub const fn token(pos: usize) -> Self {
        Self {
            start: pos,
            end: pos.saturating_add(1),
        }
    }

    /// Constructs a `B=16` sub-box token span `[sub_box * 16, (sub_box + 1) * 16)`.
    #[must_use]
    pub const fn sub_box(sub_box_idx: usize) -> Self {
        let start = sub_box_idx.saturating_mul(DC_BOX_BLOCK_TOKENS);
        Self {
            start,
            end: start.saturating_add(DC_BOX_BLOCK_TOKENS),
        }
    }

    /// Constructs a `64`-token page span `[page_id * 64, (page_id + 1) * 64)`.
    #[must_use]
    pub const fn page(page_id: usize) -> Self {
        let start = page_id.saturating_mul(KV_PAGE_TOKENS);
        Self {
            start,
            end: start.saturating_add(KV_PAGE_TOKENS),
        }
    }
}

/// Contiguous run of cold `64`-token pages merged for sequential `DirectBlockIo` batch reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedPageRun {
    /// First logical `64`-token page index in the contiguous run.
    pub start_page: usize,
    /// Number of consecutive pages in this run (`>= 1`).
    pub page_count: usize,
}

/// Result of [`expand_and_coalesce_spans`]: expanded sub-boxes, filtered cold pages, and merged runs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CoalescedSpanPlan {
    /// Sorted, deduplicated `B=16` sub-box indices touched after `[-before..+after]` expansion.
    pub expanded_sub_boxes: Vec<usize>,
    /// Sorted, deduplicated cold `64`-token pages requiring NVMe I/O (excluding `L0`/`L1_hot`/`L4`).
    pub cold_pages: Vec<usize>,
    /// Adjacent `cold_pages` merged into contiguous runs for sequential `DirectBlockIo` coalescing.
    pub page_runs: Vec<CoalescedPageRun>,
    /// Count of unique expanded pages skipped because they belong to `L0` sink or `L1_hot`.
    pub skipped_hot_pages: usize,
    /// Count of unique expanded pages skipped because they are already resident in `L4`.
    pub skipped_resident_pages: usize,
}

impl CoalescedSpanPlan {
    /// Converts `cold_pages` into a deduplicated, offset-sorted [`PreIoReadPlan`] for `DirectBlockIo`.
    #[must_use]
    pub fn to_pre_io_plan(
        &self,
        layer: u16,
        head_group: u16,
        requester_id: usize,
        offset_for: impl Fn(ColdBlockKey) -> u64,
    ) -> PreIoReadPlan {
        let reqs: Vec<ColdBlockRequest> = self
            .cold_pages
            .iter()
            .map(|&page_id| {
                let key = ColdBlockKey::new(layer, head_group, page_id as u32);
                ColdBlockRequest {
                    requester_id,
                    key,
                    file_offset: offset_for(key),
                }
            })
            .collect();
        PreIoReadPlan::build(&reqs, |_| false)
    }
}

/// Expands `spans` by `[-cfg.expand_before .. +cfg.expand_after]` tokens across `B=16` sub-box
/// and `64`-token page boundaries, filters out `L0` sink, `L1_hot` local window, and resident `L4`
/// pages, and merges adjacent pages into coalesced read runs.
#[must_use]
pub fn expand_and_coalesce_spans(
    spans: &[TokenSpan],
    total_tokens: usize,
    cfg: &L4WorkingSetConfig,
    is_l4_resident: impl Fn(usize) -> bool,
) -> CoalescedSpanPlan {
    if spans.is_empty() || total_tokens == 0 {
        return CoalescedSpanPlan::default();
    }
    let (mut sub_boxes, mut expanded_pages) = (Vec::new(), Vec::new());
    for &span in spans {
        if span.start >= span.end || span.start >= total_tokens {
            continue;
        }
        let exp_start = span.start.saturating_sub(cfg.expand_before);
        let exp_end = span
            .end
            .min(total_tokens)
            .saturating_add(cfg.expand_after)
            .min(total_tokens);
        if exp_start < exp_end {
            let last = exp_end - 1;
            sub_boxes.extend(exp_start / DC_BOX_BLOCK_TOKENS..=last / DC_BOX_BLOCK_TOKENS);
            expanded_pages.extend(exp_start / KV_PAGE_TOKENS..=last / KV_PAGE_TOKENS);
        }
    }
    sub_boxes.sort_unstable();
    sub_boxes.dedup();
    expanded_pages.sort_unstable();
    expanded_pages.dedup();

    let (mut cold_pages, mut skipped_hot_pages, mut skipped_resident_pages) =
        (Vec::with_capacity(expanded_pages.len()), 0, 0);
    for page_id in expanded_pages {
        if cfg.is_hot_page(page_id, total_tokens) {
            skipped_hot_pages += 1;
        } else if is_l4_resident(page_id) {
            skipped_resident_pages += 1;
        } else {
            cold_pages.push(page_id);
        }
    }
    let mut page_runs = Vec::new();
    for &p in &cold_pages {
        match page_runs.last_mut() {
            Some(CoalescedPageRun {
                start_page,
                page_count,
            }) if p == *start_page + *page_count => *page_count += 1,
            _ => page_runs.push(CoalescedPageRun {
                start_page: p,
                page_count: 1,
            }),
        }
    }
    CoalescedSpanPlan {
        expanded_sub_boxes: sub_boxes,
        cold_pages,
        page_runs,
        skipped_hot_pages,
        skipped_resident_pages,
    }
}

/// Re-entrant counter step helper for `L4` working-set freeze depth (`true` increments,
/// `false` saturating-decrements), returning the updated nesting depth.
#[inline]
pub(crate) fn step_freeze_depth(depth: &mut u32, frozen: bool) -> u32 {
    *depth = if frozen {
        depth.saturating_add(1)
    } else {
        depth.saturating_sub(1)
    };
    *depth
}

/// Active/staging bank selector for double-buffered `L4` working-set residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BankId {
    /// Primary bank A (`index 0`).
    BankA = 0,
    /// Alternate bank B (`index 1`).
    BankB = 1,
}

impl BankId {
    /// Returns the opposite bank (staging bank when called on active bank).
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::BankA => Self::BankB,
            Self::BankB => Self::BankA,
        }
    }

    #[inline]
    const fn idx(self) -> usize {
        self as usize
    }
}

/// Per-layer residency and refresh statistics from [`SparseWorkingSet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkingSetLayerStats {
    /// Currently active bank serving GPU reads.
    pub active_bank: BankId,
    /// Number of cold pages currently resident in the active bank.
    pub active_page_count: usize,
    /// Whether the staging bank has a refresh prepared and awaiting swap.
    pub staging_pending: bool,
    /// Cumulative number of completed double-buffer bank swaps.
    pub refresh_count: u64,
    /// Cumulative number of non-refresh decode steps reusing the active bank.
    pub reuse_count: u64,
    /// Most recent decode step at which a refresh swap committed (`None` if never refreshed).
    pub last_refresh_step: Option<u64>,
}

#[derive(Debug, Clone)]
struct LayerWorkingSet {
    banks: [Vec<usize>; 2],
    active: BankId,
    staging_pending: bool,
    last_refresh_step: Option<u64>,
    refresh_count: u64,
    reuse_count: u64,
}

impl Default for LayerWorkingSet {
    fn default() -> Self {
        Self {
            banks: [Vec::new(), Vec::new()],
            active: BankId::BankA,
            staging_pending: false,
            last_refresh_step: None,
            refresh_count: 0,
            reuse_count: 0,
        }
    }
}

/// Double-buffered, layer-staggered `L4` working-set scheduler across `num_layers` KV layers.
///
/// Layer `l` refreshes on `(decode_step + l) % refresh_interval == 0` into its inactive staging
/// bank while GPU attention reads uninterrupted from the active bank, then atomically swaps banks.
#[derive(Debug, Clone)]
pub struct SparseWorkingSet {
    cfg: L4WorkingSetConfig,
    layers: Vec<LayerWorkingSet>,
    working_set_freeze_depth: u32,
}

/// Backward-compatible alias for [`SparseWorkingSet`].
pub type StaggeredL4WorkingSet = SparseWorkingSet;

impl SparseWorkingSet {
    /// Creates a new double-buffered staggered working set for `num_layers` KV layers.
    pub fn new(num_layers: usize, cfg: L4WorkingSetConfig) -> Result<Self, KvError> {
        if num_layers == 0 {
            return Err(KvError::InvalidPlan(
                "SparseWorkingSet requires num_layers > 0",
            ));
        }
        cfg.validate()?;
        Ok(Self {
            cfg,
            layers: vec![LayerWorkingSet::default(); num_layers],
            working_set_freeze_depth: 0,
        })
    }

    /// Returns the working-set configuration.
    #[must_use]
    pub const fn config(&self) -> L4WorkingSetConfig {
        self.cfg
    }
    /// Re-entrantly increments (`true`) or saturating-decrements (`false`) the freeze depth.
    pub fn set_working_set_frozen(&mut self, frozen: bool) {
        step_freeze_depth(&mut self.working_set_freeze_depth, frozen);
    }
    /// Freezes or unfreezes working-set refreshes and bank swaps (alias for [`Self::set_working_set_frozen`]).
    pub fn set_frozen(&mut self, frozen: bool) {
        self.set_working_set_frozen(frozen);
    }
    /// Current re-entrant working-set freeze depth (`0` = unfrozen).
    #[must_use]
    pub const fn working_set_freeze_depth(&self) -> u32 {
        self.working_set_freeze_depth
    }
    /// Returns `true` when refreshes and bank swaps are currently frozen (`depth > 0`).
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        self.working_set_freeze_depth > 0
    }
    /// Returns `true` when `layer_idx` is scheduled to refresh at `decode_step`.
    #[must_use]
    pub fn should_refresh(&self, layer_idx: usize, decode_step: u64) -> bool {
        !self.is_frozen()
            && layer_idx < self.layers.len()
            && decode_step
                .wrapping_add(layer_idx as u64)
                .is_multiple_of(self.cfg.refresh_interval as u64)
    }
    /// Active bank currently serving GPU attention reads for `layer_idx`.
    #[must_use]
    pub fn active_bank_id(&self, layer_idx: usize) -> BankId {
        self.layers[layer_idx].active
    }
    /// Sorted cold page IDs currently resident in `layer_idx`'s active bank.
    #[must_use]
    pub fn active_pages(&self, layer_idx: usize) -> &[usize] {
        let l = &self.layers[layer_idx];
        &l.banks[l.active.idx()]
    }
    /// Returns `true` if `page_id` is already resident in `layer_idx`'s active `L4` bank.
    #[must_use]
    pub fn is_active_resident(&self, layer_idx: usize, page_id: usize) -> bool {
        self.layers
            .get(layer_idx)
            .is_some_and(|l| l.banks[l.active.idx()].binary_search(&page_id).is_ok())
    }
    /// Records a non-refresh decode step that reused `layer_idx`'s active bank without I/O.
    pub fn record_reuse(&mut self, layer_idx: usize) {
        if let Some(l) = self.layers.get_mut(layer_idx) {
            l.reuse_count += 1;
        }
    }

    /// Populates `layer_idx`'s staging bank with `pages` without disturbing the active bank.
    pub fn begin_stage_refresh(
        &mut self,
        layer_idx: usize,
        mut pages: Vec<usize>,
    ) -> Result<BankId, KvError> {
        if self.is_frozen() {
            return Err(KvError::InvalidPlan(
                "cannot begin L4 staging refresh while working set is frozen",
            ));
        }
        let l = self.layers.get_mut(layer_idx).ok_or(KvError::InvalidPlan(
            "L4 working set layer_idx out of bounds",
        ))?;
        pages.sort_unstable();
        pages.dedup();
        let staging = l.active.other();
        l.banks[staging.idx()] = pages;
        l.staging_pending = true;
        Ok(staging)
    }

    /// Atomically swaps `layer_idx`'s staging bank into the active role and updates refresh stats.
    pub fn commit_staging_swap(
        &mut self,
        layer_idx: usize,
        decode_step: u64,
    ) -> Result<BankId, KvError> {
        if self.is_frozen() {
            return Err(KvError::InvalidPlan(
                "cannot swap L4 working-set banks while frozen",
            ));
        }
        let l = self.layers.get_mut(layer_idx).ok_or(KvError::InvalidPlan(
            "L4 working set layer_idx out of bounds",
        ))?;
        if !l.staging_pending {
            return Err(KvError::InvalidPlan(
                "commit_staging_swap called with no pending staging refresh",
            ));
        }
        l.active = l.active.other();
        l.staging_pending = false;
        l.last_refresh_step = Some(decode_step);
        l.refresh_count += 1;
        Ok(l.active)
    }

    /// Discards any pending staging bank contents for `layer_idx`, preserving the active bank.
    pub fn cancel_staging(&mut self, layer_idx: usize) {
        if let Some(l) = self.layers.get_mut(layer_idx) {
            l.banks[l.active.other().idx()].clear();
            l.staging_pending = false;
        }
    }

    /// Returns per-layer residency and refresh statistics.
    #[must_use]
    pub fn layer_stats(&self, layer_idx: usize) -> WorkingSetLayerStats {
        let l = &self.layers[layer_idx];
        WorkingSetLayerStats {
            active_bank: l.active,
            active_page_count: l.banks[l.active.idx()].len(),
            staging_pending: l.staging_pending,
            refresh_count: l.refresh_count,
            reuse_count: l.reuse_count,
            last_refresh_step: l.last_refresh_step,
        }
    }

    /// Drops resident/staged page entries strictly past `valid_tokens` (e.g. speculative rollback).
    pub fn truncate_to_tokens(&mut self, valid_tokens: usize) {
        let keep_pages = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        for l in &mut self.layers {
            for bank in &mut l.banks {
                bank.retain(|&p| p < keep_pages);
            }
            if l.staging_pending && l.banks[l.active.other().idx()].is_empty() {
                l.staging_pending = false;
            }
        }
    }

    /// Resets all layer banks, freeze depth, and statistics for a fresh sequence.
    pub fn reset(&mut self) {
        self.working_set_freeze_depth = 0;
        self.layers.fill_with(LayerWorkingSet::default);
    }
}

/// Lifetime hit/miss/eviction/invalidation counters for [`HostSparseKvSlotCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SparseSlotCacheStats {
    /// Total slot cache hits.
    pub hits: u64,
    /// Total slot cache misses (inserts).
    pub misses: u64,
    /// Total clock evictions of previously occupied slots.
    pub evictions: u64,
    /// Total positions invalidated by `invalidate_from`.
    pub invalidations: u64,
}

#[derive(Debug, Clone, Copy)]
struct ClockSlot {
    pos: i32,
    pinned_gen: u32,
    ref_bit: u8,
}

impl ClockSlot {
    const EMPTY: Self = Self {
        pos: -1,
        pinned_gen: 0,
        ref_bit: 0,
    };
}

/// Per-layer Pinned-Clock VRAM KV slot cache over `[slot_begin .. slot_begin + slot_cap)`.
#[derive(Debug, Clone, Default)]
pub struct HostSparseKvSlotCache {
    slot_begin: usize,
    slot_cap: usize,
    cursor: usize,
    batch_gen: u32,
    max_cached_pos: i32,
    stats: SparseSlotCacheStats,
    pos_to_slot: Vec<i32>,
    slots: Vec<ClockSlot>,
}

impl HostSparseKvSlotCache {
    /// Initializes or reconfigures storage for `max_positions` and `[slot_begin .. slot_begin + slot_cap)`.
    pub fn ensure_initialized(&mut self, max_positions: usize, slot_begin: usize, slot_cap: usize) {
        if max_positions == 0 || slot_cap == 0 {
            self.pos_to_slot.clear();
            self.slots.clear();
            (self.slot_begin, self.slot_cap) = (0, 0);
            return self.reset_cursors();
        }
        if self.pos_to_slot.len() == max_positions
            && self.slot_begin == slot_begin
            && self.slots.len() == slot_cap
        {
            return;
        }
        (self.slot_begin, self.slot_cap) = (slot_begin, slot_cap);
        self.pos_to_slot = vec![-1; max_positions];
        self.slots = vec![ClockSlot::EMPTY; slot_cap];
        self.reset_cursors();
    }

    /// Returns `true` when the cache has a non-empty slot ring.
    #[must_use]
    pub fn initialized(&self) -> bool {
        self.slot_cap > 0 && !self.slots.is_empty()
    }
    /// Base VRAM slot index managed by this cache.
    #[must_use]
    pub const fn slot_begin(&self) -> usize {
        self.slot_begin
    }
    /// Number of VRAM slots managed by this cache.
    #[must_use]
    pub const fn slot_cap(&self) -> usize {
        self.slot_cap
    }
    /// Highest cached logical position (`-1` when empty).
    #[must_use]
    pub const fn max_cached_pos(&self) -> i32 {
        self.max_cached_pos
    }
    /// Returns cumulative cache counters.
    #[must_use]
    pub const fn stats(&self) -> SparseSlotCacheStats {
        self.stats
    }

    /// Clears all cached mappings while preserving allocated capacity.
    pub fn reset(&mut self) {
        if self.max_cached_pos >= 0 && !self.pos_to_slot.is_empty() {
            let n = self.pos_to_slot.len().min(self.max_cached_pos as usize + 1);
            self.pos_to_slot[..n].fill(-1);
            self.slots.fill(ClockSlot::EMPTY);
        }
        self.reset_cursors();
    }

    /// Pre-warms `[slot_begin .. min(n_tok, slot_begin + slot_cap))` as identity-mapped VRAM slots.
    pub fn seed_identity_prefix(&mut self, n_tok: usize) {
        self.reset();
        let end = n_tok.min(self.slot_begin + self.slot_cap);
        if self.slot_cap == 0 || end <= self.slot_begin {
            return;
        }
        if end > self.pos_to_slot.len() {
            self.pos_to_slot.resize(end, -1);
        }
        for pos in self.slot_begin..end {
            self.pos_to_slot[pos] = pos as i32;
            self.slots[pos - self.slot_begin] = ClockSlot {
                pos: pos as i32,
                pinned_gen: 0,
                ref_bit: 1,
            };
        }
        let filled = end - self.slot_begin;
        self.cursor = if filled < self.slot_cap { filled } else { 0 };
        self.max_cached_pos = (end - 1) as i32;
    }

    /// Starts a new intra-batch pinning epoch so earlier rows in the batch cannot be evicted.
    pub fn begin_batch(&mut self) {
        self.batch_gen = self.batch_gen.wrapping_add(1);
        if self.batch_gen == 0 {
            for s in &mut self.slots {
                s.pinned_gen = 0;
            }
            self.batch_gen = 1;
        }
    }

    /// Returns `true` if `pos` is currently resident and pinned in the active batch epoch.
    #[must_use]
    pub fn is_pinned_in_batch(&self, pos: i32) -> bool {
        let s = self.slot_of(pos);
        s >= self.slot_begin as i32
            && self.slots[(s as usize) - self.slot_begin].pinned_gen == self.batch_gen
    }

    /// Returns the mapped VRAM slot for `pos`, or `-1` if absent.
    #[must_use]
    pub fn slot_of(&self, pos: i32) -> i32 {
        usize::try_from(pos)
            .ok()
            .and_then(|u| self.pos_to_slot.get(u).copied())
            .unwrap_or(-1)
    }

    /// Looks up `pos` or inserts it using second-chance Clock eviction, returning `(vram_slot, is_miss)`.
    pub fn lookup_or_insert(&mut self, pos: i32) -> Result<(i32, bool), EngineError> {
        if pos < 0 || self.slot_cap == 0 {
            return Err(CacheErr(
                "lookup_or_insert requires pos >= 0 and initialized cache",
            ));
        }
        let upos = pos as usize;
        if upos >= self.pos_to_slot.len() {
            self.pos_to_slot.resize(upos + 1, -1);
        }
        let existing = self.pos_to_slot[upos];
        if existing >= self.slot_begin as i32 {
            let s = &mut self.slots[(existing as usize) - self.slot_begin];
            (s.pinned_gen, s.ref_bit) = (self.batch_gen, 1);
            self.stats.hits += 1;
            return Ok((existing, false));
        }
        let mut victim = None;
        for _ in 0..(2 * self.slot_cap) {
            let idx = self.cursor;
            self.cursor = (idx + 1) % self.slot_cap;
            let s = &mut self.slots[idx];
            if s.pinned_gen == self.batch_gen {
                continue;
            }
            if s.pos >= 0 && s.ref_bit != 0 {
                s.ref_bit = 0;
                continue;
            }
            victim = Some(idx);
            break;
        }
        let uv = victim.ok_or(CacheErr("all slots are pinned in the current batch"))?;
        if self.slots[uv].pos >= 0 {
            self.pos_to_slot[self.slots[uv].pos as usize] = -1;
            self.stats.evictions += 1;
        }
        let vram_slot = (self.slot_begin + uv) as i32;
        self.slots[uv] = ClockSlot {
            pos,
            pinned_gen: self.batch_gen,
            ref_bit: 1,
        };
        self.pos_to_slot[upos] = vram_slot;
        self.max_cached_pos = self.max_cached_pos.max(pos);
        self.stats.misses += 1;
        Ok((vram_slot, true))
    }

    /// Invalidates all cached positions `>= first_pos` (used on speculative verify rollback).
    pub fn invalidate_from(&mut self, first_pos: i32) {
        if self.max_cached_pos < 0 || first_pos > self.max_cached_pos {
            return;
        }
        let first = first_pos.max(0);
        let mut new_max = -1;
        for idx in 0..self.slot_cap {
            let p = self.slots[idx].pos;
            if p >= first {
                if let Some(entry) = self.pos_to_slot.get_mut(p as usize) {
                    *entry = -1;
                }
                self.slots[idx] = ClockSlot::EMPTY;
                self.stats.invalidations += 1;
            } else {
                new_max = new_max.max(p);
            }
        }
        self.max_cached_pos = new_max;
    }

    #[inline]
    fn reset_cursors(&mut self) {
        (self.cursor, self.batch_gen, self.max_cached_pos) = (0, 1, -1);
    }
}

type KvSrc<'a> = (&'a [u8], &'a [u16], &'a [u8], &'a [u16]);
type KvDst<'a> = (&'a mut [u8], &'a mut [u16], &'a mut [u8], &'a mut [u16]);

fn gather_kv_pairs_core(
    (sk, sks, sv, svs): KvSrc<'_>,
    (dk, dks, dv, dvs): &mut KvDst<'_>,
    pairs: impl Iterator<Item = (usize, usize)>,
    bounds: Option<(usize, usize)>,
    (n_kvh, hd): (usize, usize),
) -> Result<(), EngineError> {
    if n_kvh == 0 || hd == 0 {
        return Err(CacheErr("n_kv_heads and head_dim must be > 0"));
    }
    let Some((max_src, max_dst)) = bounds else {
        return Ok(());
    };
    let min_s = (max_src / KV_PAGE_TOKENS + 1) * n_kvh * KV_PAGE_TOKENS;
    let min_d = (max_dst / KV_PAGE_TOKENS + 1) * n_kvh * KV_PAGE_TOKENS;
    if sks.len() < min_s || svs.len() < min_s || sk.len() < min_s * hd || sv.len() < min_s * hd {
        return Err(CacheErr("source KV page/scale slices too small"));
    }
    if dks.len() < min_d || dvs.len() < min_d || dk.len() < min_d * hd || dv.len() < min_d * hd {
        return Err(CacheErr(
            "destination staging KV page/scale slices too small",
        ));
    }
    for (src_pos, dst_i) in pairs {
        let (sp, ss) = (src_pos / KV_PAGE_TOKENS, src_pos % KV_PAGE_TOKENS);
        let (dp, ds) = (dst_i / KV_PAGE_TOKENS, dst_i % KV_PAGE_TOKENS);
        for kvh in 0..n_kvh {
            let so = (sp * n_kvh + kvh) * KV_PAGE_TOKENS + ss;
            let doff = (dp * n_kvh + kvh) * KV_PAGE_TOKENS + ds;
            (dks[doff], dvs[doff]) = (sks[so], svs[so]);
            dk[doff * hd..(doff + 1) * hd].copy_from_slice(&sk[so * hd..(so + 1) * hd]);
            dv[doff * hd..(doff + 1) * hd].copy_from_slice(&sv[so * hd..(so + 1) * hd]);
        }
    }
    Ok(())
}

/// Raw-byte `[k, v, ks, vs]` scatter helper used by host/NVMe sparse KV staging.
pub(crate) fn gather_kv_byte_pairs(
    src: [&[u8]; 4],
    dst: &mut [&mut [u8]; 4],
    pairs: &[(usize, usize)],
    dims: (usize, usize),
) -> Result<(), EngineError> {
    let [dk, dv, dks, dvs] = dst;
    let sks = bytemuck::try_cast_slice(src[2]).map_err(|_| CacheErr("unaligned KV scale slice"))?;
    let svs = bytemuck::try_cast_slice(src[3]).map_err(|_| CacheErr("unaligned KV scale slice"))?;
    let dks = bytemuck::try_cast_slice_mut(dks)
        .map_err(|_| CacheErr("unaligned mutable KV scale slice"))?;
    let dvs = bytemuck::try_cast_slice_mut(dvs)
        .map_err(|_| CacheErr("unaligned mutable KV scale slice"))?;
    let bounds = (!pairs.is_empty()).then(|| {
        pairs
            .iter()
            .fold((0, 0), |(ms, md), &(s, d)| (ms.max(s), md.max(d)))
    });
    gather_kv_pairs_core(
        (src[0], sks, src[1], svs),
        &mut (&mut **dk, dks, &mut **dv, dvs),
        pairs.iter().copied(),
        bounds,
        dims,
    )
}

/// Gathers `selected_positions` from paged Q8_0 host KV storage into contiguous staging pages.
#[expect(
    clippy::too_many_arguments,
    reason = "public K/V data and scale gather helper re-exported at crate root"
)]
pub fn gather_host_kv_tokens(
    src_k_pages: &[u8],
    src_k_scales: &[u16],
    src_v_pages: &[u8],
    src_v_scales: &[u16],
    dst_k_pages: &mut [u8],
    dst_k_scales: &mut [u16],
    dst_v_pages: &mut [u8],
    dst_v_scales: &mut [u16],
    selected_positions: &[i32],
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<(), EngineError> {
    let max_src = selected_positions.iter().try_fold(0usize, |m, &p| {
        usize::try_from(p)
            .map(|u| m.max(u))
            .map_err(|_| CacheErr("selected_positions contains negative token index"))
    })?;
    let pairs = selected_positions
        .iter()
        .enumerate()
        .map(|(i, &p)| (p as usize, i));
    let bounds = (!selected_positions.is_empty()).then(|| (max_src, selected_positions.len() - 1));
    gather_kv_pairs_core(
        (src_k_pages, src_k_scales, src_v_pages, src_v_scales),
        &mut (dst_k_pages, dst_k_scales, dst_v_pages, dst_v_scales),
        pairs,
        bounds,
        (n_kv_heads, head_dim),
    )
}
