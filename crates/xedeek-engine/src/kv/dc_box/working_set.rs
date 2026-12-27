//! Generic `DC-Box` `L0`/`L1_hot`/`L4` staggered double-buffered working-set manager,
//! `[-1..+4]` cross-boundary span expansion & NVMe coalescing, and NVMe APST keepalive helper.

use std::fs::{self, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use xedeek_cpu_moe::dc_box::DC_BOX_BLOCK_TOKENS;
use xedeek_cpu_moe::{
    new_io_activity_tracker, ApstKeepaliveConfig, CpuMoeError, DirectBlockIo, NvmeApstKeepalive,
    DIRECT_BLOCK_ALIGN,
};

use crate::kv::{KvError, KV_PAGE_TOKENS};

use super::{ColdBlockKey, ColdBlockRequest, PreIoReadPlan};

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

const APST_PROBE_FILENAME: &str = ".xedeek_apst_probe";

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
        if total_tokens == 0 {
            return false;
        }
        let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
        if page_id >= total_pages {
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
    /// Constructs a half-open token span `[start, end)`.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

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

impl CoalescedPageRun {
    /// Exclusive end page index (`start_page + page_count`).
    #[must_use]
    pub const fn end_page(&self) -> usize {
        self.start_page + self.page_count
    }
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
        let requests: Vec<ColdBlockRequest> = self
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
        PreIoReadPlan::build(&requests, |_| false)
    }
}

/// Expands `spans` by `[-cfg.expand_before .. +cfg.expand_after]` tokens across `B=16` sub-box
/// and `64`-token page boundaries, filters out `L0` sink, `L1_hot` local window, and pages where
/// `is_l4_resident(page_id)` is `true`, and merges adjacent pages into coalesced read runs.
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
    let mut sub_boxes = Vec::new();
    let mut expanded_pages = Vec::new();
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
        if exp_start >= exp_end {
            continue;
        }
        let last_tok = exp_end - 1;
        sub_boxes.extend(exp_start / DC_BOX_BLOCK_TOKENS..=last_tok / DC_BOX_BLOCK_TOKENS);
        expanded_pages.extend(exp_start / KV_PAGE_TOKENS..=last_tok / KV_PAGE_TOKENS);
    }
    sub_boxes.sort_unstable();
    sub_boxes.dedup();
    expanded_pages.sort_unstable();
    expanded_pages.dedup();

    let mut cold_pages = Vec::with_capacity(expanded_pages.len());
    let mut skipped_hot_pages = 0usize;
    let mut skipped_resident_pages = 0usize;
    for page_id in expanded_pages {
        if cfg.is_hot_page(page_id, total_tokens) {
            skipped_hot_pages += 1;
        } else if is_l4_resident(page_id) {
            skipped_resident_pages += 1;
        } else {
            cold_pages.push(page_id);
        }
    }

    let page_runs = merge_contiguous_pages(&cold_pages);
    CoalescedSpanPlan {
        expanded_sub_boxes: sub_boxes,
        cold_pages,
        page_runs,
        skipped_hot_pages,
        skipped_resident_pages,
    }
}

fn merge_contiguous_pages(sorted_pages: &[usize]) -> Vec<CoalescedPageRun> {
    if sorted_pages.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut start = sorted_pages[0];
    let mut len = 1usize;
    for &p in &sorted_pages[1..] {
        if p == start + len {
            len += 1;
        } else {
            runs.push(CoalescedPageRun {
                start_page: start,
                page_count: len,
            });
            start = p;
            len = 1;
        }
    }
    runs.push(CoalescedPageRun {
        start_page: start,
        page_count: len,
    });
    runs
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

/// Per-layer residency and refresh statistics from [`StaggeredL4WorkingSet`].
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
pub struct StaggeredL4WorkingSet {
    cfg: L4WorkingSetConfig,
    layers: Vec<LayerWorkingSet>,
    working_set_freeze_depth: u32,
}

impl StaggeredL4WorkingSet {
    /// Creates a new double-buffered staggered working set for `num_layers` KV layers.
    pub fn new(num_layers: usize, cfg: L4WorkingSetConfig) -> Result<Self, KvError> {
        if num_layers == 0 {
            return Err(KvError::InvalidPlan(
                "StaggeredL4WorkingSet requires num_layers > 0",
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

    /// Number of tracked KV layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Re-entrantly increments (`true`) or saturating-decrements (`false`) the freeze depth.
    ///
    /// While `working_set_freeze_depth() > 0`, all `L4` working-set refreshes and double-buffer
    /// bank swaps are suppressed.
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

    /// Returns `true` when `layer_idx` is scheduled to refresh at `decode_step`:
    /// `!is_frozen() && (decode_step + layer_idx) % refresh_interval == 0`.
    #[must_use]
    pub fn should_refresh(&self, layer_idx: usize, decode_step: u64) -> bool {
        if self.is_frozen() || layer_idx >= self.layers.len() {
            return false;
        }
        let phase = decode_step.wrapping_add(layer_idx as u64);
        phase.is_multiple_of(self.cfg.refresh_interval as u64)
    }

    /// Active bank currently serving GPU attention reads for `layer_idx`.
    #[must_use]
    pub fn active_bank_id(&self, layer_idx: usize) -> BankId {
        self.layers[layer_idx].active
    }

    /// Inactive staging bank receiving async prefetches for `layer_idx`.
    #[must_use]
    pub fn staging_bank_id(&self, layer_idx: usize) -> BankId {
        self.layers[layer_idx].active.other()
    }

    /// Sorted cold page IDs currently resident in `layer_idx`'s active bank.
    #[must_use]
    pub fn active_pages(&self, layer_idx: usize) -> &[usize] {
        let l = &self.layers[layer_idx];
        &l.banks[l.active.idx()]
    }

    /// Sorted cold page IDs currently staged in `layer_idx`'s staging bank.
    #[must_use]
    pub fn staging_pages(&self, layer_idx: usize) -> &[usize] {
        let l = &self.layers[layer_idx];
        &l.banks[l.active.other().idx()]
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
    ///
    /// Returns the staging [`BankId`] ready for async NVMe/H2D population.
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
            let staging = l.active.other();
            l.banks[staging.idx()].clear();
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
        for l in &mut self.layers {
            *l = LayerWorkingSet::default();
        }
    }
}

/// Ensures a `>= 4096 B` probe file exists in `dir` and spawns an optional [`NvmeApstKeepalive`]
/// wired to `activity`. Returns `Ok(None)` when disabled (`!cfg.enabled || cfg.interval_ms == 0`).
pub(crate) fn spawn_apst_keepalive_in_dir(
    dir: &Path,
    cfg: ApstKeepaliveConfig,
    activity: Arc<AtomicU64>,
) -> Result<Option<NvmeApstKeepalive>, io::Error> {
    if !cfg.enabled || cfg.interval_ms == 0 {
        return Ok(None);
    }
    fs::create_dir_all(dir)?;
    let probe_path = dir.join(APST_PROBE_FILENAME);
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&probe_path)?;
    if file.metadata()?.len() < DIRECT_BLOCK_ALIGN as u64 {
        file.set_len(DIRECT_BLOCK_ALIGN as u64)?;
    }
    drop(file);
    NvmeApstKeepalive::spawn(&probe_path, cfg, activity)
        .map_err(|e| io::Error::other(e.to_string()))
}

/// Opens a [`DirectBlockIo`] pre-wired with a shared I/O activity tracker for APST keepalive.
pub(crate) fn open_tracked_block_io(
    queue_depth: usize,
    block_bytes: usize,
) -> Result<(DirectBlockIo, Arc<AtomicU64>), CpuMoeError> {
    let activity = new_io_activity_tracker();
    let io =
        DirectBlockIo::new_with_activity_tracker(queue_depth, block_bytes, Arc::clone(&activity))?;
    Ok((io, activity))
}
