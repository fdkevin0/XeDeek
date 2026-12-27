//! Qwen4 QSA 3-layer lookahead (`N-3 -> N`) async `io_uring` prefetch scheduler.
//!
//! Couples optional [`MFlashKvOverlay`] prediction with [`StaggeredL4WorkingSet`] double-buffered
//! banks and `[-1..+4]` [`expand_and_coalesce_spans`] coalescing over [`QsaColdBlockPool`].

use std::cmp::Ordering;
use std::sync::Arc;

use half::f16;
use xedeek_core::ModelConfig;
use xedeek_hf::mflashkv::{MFlashKvOverlay, MFlashKvOverlayLayer, MFLASHKV_LOOKAHEAD_LAYERS};

use crate::kv::dc_box::{
    expand_and_coalesce_spans, BankId, L4WorkingSetConfig, StaggeredL4WorkingSet, TokenSpan,
};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

use super::qsa_cold_pool::QsaColdBlockPool;

/// Cumulative telemetry for [`QsaLookaheadScheduler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QsaLookaheadStats {
    /// Trigger events where an async `io_uring` lookahead prefetch was evaluated and submitted.
    pub triggers_fired: u64,
    /// Total cold pages submitted asynchronously via `DirectBlockIo::submit_read_blocks_async`.
    pub async_pages_submitted: u64,
    /// Total completed prefetches reaped at target QSA layers via `reap_read_blocks_async`.
    pub reaps_completed: u64,
    /// Total double-buffered `L4` staging->active bank swaps committed.
    pub bank_swaps: u64,
    /// Non-refresh steps that reused the active `L4` bank without issuing NVMe I/O.
    pub refresh_reuses: u64,
    /// In-flight lookahead prefetches cancelled/drained on reset, rollback, error, or drop.
    pub cancellations: u64,
    /// Predictions driven by an attached `MFlashKvOverlay`.
    pub overlay_predictions: u64,
    /// Predictions driven by `DC-Box` fallback spans when no overlay is attached.
    pub fallback_predictions: u64,
}

/// Outcome of triggering [`QsaLookaheadScheduler`] at layer `N - lookahead_layers`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LookaheadTriggerOutcome {
    /// No overlay attached (and no fallback spans provided): 0-overhead transparent fallback.
    Disabled,
    /// Current layer is not a lookahead trigger (`N - lookahead_layers`) for any QSA layer.
    NotATrigger,
    /// Target QSA layer is on a non-refresh step (or frozen) and reuses its active `L4` bank.
    ReusedActiveBank {
        /// QSA layer index whose active bank is reused.
        qsa_idx: usize,
    },
    /// Async `io_uring` prefetch submitted into the staging bank for target QSA layer `N`.
    Submitted {
        /// Transformer layer index `N` that will consume the prefetched pages.
        target_layer: usize,
        /// QSA layer index `0..num_qsa_layers`.
        qsa_idx: usize,
        /// Staging bank populated for the upcoming swap.
        staging_bank: BankId,
        /// Number of cold NVMe pages submitted asynchronously via `DirectBlockIo`.
        pages_submitted: usize,
    },
}

/// Outcome of reaping an in-flight prefetch on [`QsaLookaheadScheduler`] at QSA layer `N`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LookaheadReapOutcome {
    /// No async prefetch was in flight for this QSA layer.
    NoPrefetchInFlight,
    /// Completed `io_uring` reads were decoded into Host-USM and the staging bank became active.
    ReapedAndSwapped {
        /// QSA layer index whose bank swapped.
        qsa_idx: usize,
        /// Newly active double-buffer bank after swap.
        new_active_bank: BankId,
        /// Logical cold pages decoded into Host-USM LRU slots.
        pages_loaded: Vec<usize>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InFlightLookahead {
    target_layer: usize,
    qsa_idx: usize,
    decode_step: u64,
    submitted_reads: usize,
}

/// Qwen4 QSA 3-layer lookahead (`N-3 -> N`) asynchronous `io_uring` prefetch scheduler.
///
/// Couples optional [`MFlashKvOverlay`] prediction with [`StaggeredL4WorkingSet`] double-buffered
/// banks and `[-1..+4]` [`expand_and_coalesce_spans`] coalescing over `QsaColdBlockPool`.
/// When `overlay` is `None` (and no fallback spans are supplied), all trigger/reap hooks return
/// immediately with zero overhead.
pub struct QsaLookaheadScheduler {
    overlay: Option<Arc<MFlashKvOverlay>>,
    working_set: StaggeredL4WorkingSet,
    /// Pairs of `(target_transformer_layer, qsa_idx)`.
    qsa_targets: Vec<(usize, usize)>,
    in_flight: Option<InFlightLookahead>,
    stats: QsaLookaheadStats,
}

impl QsaLookaheadScheduler {
    /// Creates a lookahead scheduler for explicit QSA transformer layer indices `qsa_target_layers`.
    pub fn new(
        qsa_target_layers: Vec<usize>,
        cfg: L4WorkingSetConfig,
        overlay: Option<Arc<MFlashKvOverlay>>,
    ) -> Result<Self, EngineError> {
        let num_qsa = qsa_target_layers.len();
        let working_set = StaggeredL4WorkingSet::new(num_qsa, cfg)?;
        let qsa_targets = qsa_target_layers
            .into_iter()
            .enumerate()
            .map(|(qi, layer)| (layer, qi))
            .collect();
        Ok(Self {
            overlay,
            working_set,
            qsa_targets,
            in_flight: None,
            stats: QsaLookaheadStats::default(),
        })
    }

    /// Creates a lookahead scheduler matching all non-GDN (QSA) layers in `model_cfg`.
    pub fn from_model_config(
        model_cfg: &ModelConfig,
        ws_cfg: L4WorkingSetConfig,
        overlay: Option<Arc<MFlashKvOverlay>>,
    ) -> Result<Self, EngineError> {
        let qsa_layers: Vec<usize> = (0..model_cfg.num_hidden_layers as usize)
            .filter(|&l| !model_cfg.is_gdn_layer(l as u32))
            .collect();
        Self::new(qsa_layers, ws_cfg, overlay)
    }

    /// Returns `true` when an [`MFlashKvOverlay`] is attached.
    #[must_use]
    pub const fn is_overlay_active(&self) -> bool {
        self.overlay.is_some()
    }

    /// Attached optional [`MFlashKvOverlay`].
    #[must_use]
    pub fn overlay(&self) -> Option<&MFlashKvOverlay> {
        self.overlay.as_deref()
    }

    /// Configured lookahead distance in layers (default [`MFLASHKV_LOOKAHEAD_LAYERS`] = `3`).
    #[must_use]
    pub fn lookahead_layers(&self) -> usize {
        self.overlay
            .as_ref()
            .map_or(MFLASHKV_LOOKAHEAD_LAYERS, |o| o.lookahead_layers)
    }

    /// Borrowed staggered double-buffered `L4` working-set state.
    #[must_use]
    pub const fn working_set(&self) -> &StaggeredL4WorkingSet {
        &self.working_set
    }

    /// Mutable staggered double-buffered `L4` working-set state.
    #[cfg(test)]
    pub fn working_set_mut(&mut self) -> &mut StaggeredL4WorkingSet {
        &mut self.working_set
    }

    /// Re-entrantly freezes (`true`) or unfreezes (`false`) the `L4` working set.
    pub(crate) fn set_working_set_frozen(&mut self, frozen: bool) {
        self.working_set.set_working_set_frozen(frozen);
    }

    /// Cumulative lookahead scheduler statistics.
    #[must_use]
    pub const fn stats(&self) -> QsaLookaheadStats {
        self.stats
    }

    /// Target transformer layer index of any currently in-flight async prefetch.
    #[must_use]
    pub fn in_flight_target_layer(&self) -> Option<usize> {
        self.in_flight.as_ref().map(|f| f.target_layer)
    }

    /// Resolves `(target_layer, qsa_idx)` triggered at `current_layer`, if any.
    #[must_use]
    pub fn target_for_trigger(&self, current_layer: usize) -> Option<(usize, usize)> {
        if let Some(ref ov) = self.overlay {
            let ov_layer = ov.layer_for_trigger(current_layer)?;
            return self
                .qsa_targets
                .iter()
                .copied()
                .find(|&(target, _)| target == ov_layer.target_qsa_layer);
        }
        let dist = self.lookahead_layers();
        self.qsa_targets
            .iter()
            .copied()
            .find(|&(target, _)| target >= dist && target - dist == current_layer)
    }

    /// Trigger hook invoked at layer `trigger_layer` (`N - 3`) before GPU layers `N-3..N-1` run.
    #[expect(
        clippy::too_many_arguments,
        reason = "lookahead trigger takes layer/step coordinates, optional hidden/fallback inputs, and cold pool"
    )]
    pub(crate) fn on_trigger_layer(
        &mut self,
        trigger_layer: usize,
        decode_step: u64,
        total_tokens: usize,
        hidden_f32: Option<&[f32]>,
        top_k_pages: usize,
        fallback_spans: Option<&[TokenSpan]>,
        pool: &mut QsaColdBlockPool,
    ) -> Result<LookaheadTriggerOutcome, EngineError> {
        if self.overlay.is_none() && fallback_spans.is_none() {
            return Ok(LookaheadTriggerOutcome::Disabled);
        }
        let Some((target_layer, qi)) = self.target_for_trigger(trigger_layer) else {
            return Ok(LookaheadTriggerOutcome::NotATrigger);
        };
        if !self.working_set.should_refresh(qi, decode_step) {
            self.working_set.record_reuse(qi);
            self.stats.refresh_reuses += 1;
            return Ok(LookaheadTriggerOutcome::ReusedActiveBank { qsa_idx: qi });
        }
        let spans = if let Some(ov_layer) = self
            .overlay
            .as_ref()
            .and_then(|o| o.layer_for_trigger(trigger_layer))
        {
            self.stats.overlay_predictions += 1;
            predict_overlay_candidate_spans(
                ov_layer,
                hidden_f32.unwrap_or(&[]),
                total_tokens,
                top_k_pages,
                &self.working_set.config(),
            )
        } else {
            self.stats.fallback_predictions += 1;
            fallback_spans.unwrap_or(&[]).to_vec()
        };

        let ws_cfg = self.working_set.config();
        let plan = expand_and_coalesce_spans(&spans, total_tokens, &ws_cfg, |page_id| {
            self.working_set.is_active_resident(qi, page_id)
                || pool.resident_slot_of(qi, page_id).is_some()
        });
        let full_target_plan = expand_and_coalesce_spans(&spans, total_tokens, &ws_cfg, |_| false);
        let staging_bank = self
            .working_set
            .begin_stage_refresh(qi, full_target_plan.cold_pages)?;
        let submitted = pool.submit_prefetch_layer_pages(qi, &plan.cold_pages)?;
        self.in_flight = Some(InFlightLookahead {
            target_layer,
            qsa_idx: qi,
            decode_step,
            submitted_reads: submitted,
        });
        self.stats.triggers_fired += 1;
        self.stats.async_pages_submitted += submitted as u64;
        Ok(LookaheadTriggerOutcome::Submitted {
            target_layer,
            qsa_idx: qi,
            staging_bank,
            pages_submitted: submitted,
        })
    }

    /// Reaps any in-flight lookahead prefetch for transformer layer `target_layer` (`N`) into
    /// `host` and atomically swaps the `L4` staging bank into the active role.
    #[cfg(test)]
    pub(crate) fn on_target_layer(
        &mut self,
        target_layer: usize,
        decode_step: u64,
        pool: &mut QsaColdBlockPool,
        host: &mut [&mut [u8]; 4],
    ) -> Result<LookaheadReapOutcome, EngineError> {
        let Some(qi) = self
            .in_flight
            .as_ref()
            .filter(|f| f.target_layer == target_layer)
            .map(|f| f.qsa_idx)
        else {
            return Ok(LookaheadReapOutcome::NoPrefetchInFlight);
        };
        self.reap_for_qsa_layer(qi, decode_step, pool, host)
    }

    /// Reaps any in-flight lookahead prefetch matching QSA layer index `qi` into `host` and
    /// commits the double-buffered `L4` staging->active bank swap.
    pub(crate) fn reap_for_qsa_layer(
        &mut self,
        qi: usize,
        decode_step: u64,
        pool: &mut QsaColdBlockPool,
        host: &mut [&mut [u8]; 4],
    ) -> Result<LookaheadReapOutcome, EngineError> {
        if self.working_set.is_frozen() {
            self.cancel_and_drain(pool);
            return Ok(LookaheadReapOutcome::NoPrefetchInFlight);
        }
        let Some(inf) = self.in_flight.take() else {
            return Ok(LookaheadReapOutcome::NoPrefetchInFlight);
        };
        if inf.qsa_idx != qi {
            self.in_flight = Some(inf);
            return Ok(LookaheadReapOutcome::NoPrefetchInFlight);
        }
        let pages_loaded = if inf.submitted_reads > 0 {
            pool.reap_prefetch_layer_pages(qi, host)?
        } else {
            Vec::new()
        };
        let swap_step = decode_step.max(inf.decode_step);
        let new_active_bank = self.working_set.commit_staging_swap(qi, swap_step)?;
        self.stats.reaps_completed += 1;
        self.stats.bank_swaps += 1;
        Ok(LookaheadReapOutcome::ReapedAndSwapped {
            qsa_idx: qi,
            new_active_bank,
            pages_loaded,
        })
    }

    /// Cancels and drains any in-flight async `io_uring` prefetch cleanly on error, reset, or drop.
    pub(crate) fn cancel_and_drain(&mut self, pool: &mut QsaColdBlockPool) {
        if let Some(inf) = self.in_flight.take() {
            pool.cancel_pending_prefetch();
            self.working_set.cancel_staging(inf.qsa_idx);
            self.stats.cancellations += 1;
        }
    }

    /// Truncates working-set state on speculative rollback and drains any in-flight prefetch.
    pub(crate) fn invalidate_from(
        &mut self,
        valid_end: usize,
        pool: Option<&mut QsaColdBlockPool>,
    ) {
        if let Some(p) = pool {
            self.cancel_and_drain(p);
        } else if let Some(inf) = self.in_flight.take() {
            self.working_set.cancel_staging(inf.qsa_idx);
            self.stats.cancellations += 1;
        }
        self.working_set.truncate_to_tokens(valid_end);
    }

    /// Resets scheduler and working-set state for a fresh sequence, draining any pending reads.
    pub(crate) fn reset(&mut self, pool: Option<&mut QsaColdBlockPool>) {
        if let Some(p) = pool {
            self.cancel_and_drain(p);
        } else {
            self.in_flight = None;
        }
        self.working_set.reset();
    }
}

/// Projects `hidden_f32` through `overlay_layer.weights_f16` (`[rows, cols]`) and selects up to
/// `top_k_pages` cold candidate [`TokenSpan`]s for `[-1..+4]` expansion.
pub(crate) fn predict_overlay_candidate_spans(
    layer: &MFlashKvOverlayLayer,
    hidden_f32: &[f32],
    total_tokens: usize,
    top_k_pages: usize,
    ws_cfg: &L4WorkingSetConfig,
) -> Vec<TokenSpan> {
    if total_tokens == 0 || top_k_pages == 0 || layer.rows == 0 || layer.cols == 0 {
        return Vec::new();
    }
    let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
    let cols = layer.cols.min(hidden_f32.len());
    let mut row_scores = vec![0.0f32; layer.rows];
    for (r, dst) in row_scores.iter_mut().enumerate() {
        let base = r * layer.cols;
        let mut acc = 0.0f32;
        if cols > 0 {
            for (c, &h) in hidden_f32.iter().enumerate().take(cols) {
                let w = f16::from_bits(layer.weights_f16[base + c]).to_f32();
                acc += w * h;
            }
        } else {
            for &bits in &layer.weights_f16[base..base + layer.cols] {
                acc += f16::from_bits(bits).to_f32();
            }
        }
        *dst = acc;
    }

    let mut candidates: Vec<(usize, f32)> = (0..total_pages)
        .filter(|&p| !ws_cfg.is_hot_page(p, total_tokens))
        .map(|p| (p, row_scores[p % layer.rows]))
        .collect();
    let take = top_k_pages.min(candidates.len());
    if take == 0 {
        return Vec::new();
    }
    candidates.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
            .then(Ordering::Equal)
    });
    candidates[..take]
        .iter()
        .map(|&(p, _)| TokenSpan::page(p))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::qsa_cold_pool::test_support::{make_pool, SimHost};
    use super::*;

    fn build_spilled_pool(n_pages: usize) -> (QsaColdBlockPool, SimHost) {
        let mut pool = make_pool(1, n_pages.max(64), 4);
        let wpt = pool.build_write_page_table();
        let mut host = SimHost::new(1, pool.window_pages());
        host.write_pages(&mut pool, &wpt, &(0..n_pages).collect::<Vec<_>>());
        (pool, host)
    }

    fn build_synthetic_overlay(
        target_qsa_layer: usize,
        num_pages: usize,
        cols: usize,
        hot_pages: &[usize],
    ) -> Arc<MFlashKvOverlay> {
        let mut weights_f16 = vec![f16::from_f32(-1.0).to_bits(); num_pages * cols];
        for &p in hot_pages {
            for c in 0..cols {
                weights_f16[p * cols + c] = f16::from_f32(4.0).to_bits();
            }
        }
        Arc::new(MFlashKvOverlay {
            lookahead_layers: MFLASHKV_LOOKAHEAD_LAYERS,
            layers: vec![MFlashKvOverlayLayer {
                target_qsa_layer,
                trigger_layer: target_qsa_layer.saturating_sub(MFLASHKV_LOOKAHEAD_LAYERS),
                weights_f16,
                rows: num_pages,
                cols,
            }],
        })
    }

    fn run_lookahead_layer_loop(
        sched: &mut QsaLookaheadScheduler,
        pool: &mut QsaColdBlockPool,
        host: &mut SimHost,
        num_layers: usize,
        decode_step: u64,
        total_tokens: usize,
        hidden: &[f32],
    ) -> (Vec<usize>, Vec<usize>, Option<LookaheadReapOutcome>) {
        let mut pending_at_layer = Vec::with_capacity(num_layers);
        let mut submitted_at = Vec::new();
        let mut reaped = None;
        for layer in 0..num_layers {
            let trig = sched
                .on_trigger_layer(
                    layer,
                    decode_step,
                    total_tokens,
                    Some(hidden),
                    2,
                    None,
                    pool,
                )
                .unwrap();
            if matches!(trig, LookaheadTriggerOutcome::Submitted { .. }) {
                submitted_at.push(layer);
            }
            pending_at_layer.push(pool.pending_async_reads());
            if sched.in_flight_target_layer() == Some(layer) {
                let mut h = host.planes_mut(0);
                reaped = Some(
                    sched
                        .on_target_layer(layer, decode_step, pool, &mut h)
                        .unwrap(),
                );
            }
        }
        (submitted_at, pending_at_layer, reaped)
    }

    fn expect_reaped_swap(outcome: Option<LookaheadReapOutcome>) -> (usize, BankId, Vec<usize>) {
        match outcome {
            Some(LookaheadReapOutcome::ReapedAndSwapped {
                qsa_idx,
                new_active_bank,
                pages_loaded,
            }) => (qsa_idx, new_active_bank, pages_loaded),
            other => panic!("expected ReapedAndSwapped, got {other:?}"),
        }
    }

    #[test]
    fn qsa_lookahead_scheduler_triggers_n_minus_3_overlaps_io_and_reaps_at_n() {
        // Qwen4 block: GDN layers 0, 1, 2 -> QSA target layer 3 (qsa_idx = 0).
        let (n_pages, total_tokens) = (32usize, 32 * KV_PAGE_TOKENS);
        let (mut pool, mut host) = build_spilled_pool(n_pages);
        let rpt = pool.build_read_page_table();
        let overlay = build_synthetic_overlay(3, n_pages, 4, &[5, 11]);
        let mut sched =
            QsaLookaheadScheduler::new(vec![3], L4WorkingSetConfig::default(), Some(overlay))
                .unwrap();
        let hidden = [1.0f32; 4];

        // Pages 5 and 11 (and their [-1..+4] neighbors 4, 6, 10, 12) are spilled on NVMe, not resident.
        assert!(pool.resident_slot_of(0, 5).is_none());
        assert!(pool.resident_slot_of(0, 11).is_none());

        let (submitted_at, pending_at_layer, reaped) = run_lookahead_layer_loop(
            &mut sched,
            &mut pool,
            &mut host,
            4,
            0,
            total_tokens,
            &hidden,
        );

        // Triggered strictly at layer N - 3 = 0; async reads remain pending across layers 0, 1, 2
        // and are reaped at target QSA layer 3!
        assert_eq!(submitted_at, vec![0]);
        assert!(pending_at_layer[0] >= 2);
        assert_eq!(pending_at_layer[1], pending_at_layer[0]);
        assert_eq!(pending_at_layer[2], pending_at_layer[0]);
        assert_eq!(pool.pending_async_reads(), 0);

        let (qsa_idx, new_active_bank, pages_loaded) = expect_reaped_swap(reaped);
        assert_eq!(qsa_idx, 0);
        assert_eq!(new_active_bank, BankId::BankB);
        assert!(pages_loaded.contains(&5));
        assert!(pages_loaded.contains(&11));
        assert!(pool.resident_slot_of(0, 5).is_some());
        assert!(pool.resident_slot_of(0, 11).is_some());

        // Verify byte-exact KV data decoded into Host-USM by async io_uring reap!
        let mut rem = [0i32; 2];
        let pos5 = 5 * KV_PAGE_TOKENS + 9;
        let pos11 = 11 * KV_PAGE_TOKENS + 37;
        pool.remap_positions_for_decode(0, &[pos5 as i32, pos11 as i32], 0, &mut rem)
            .unwrap();
        host.assert_tok(&rpt, 0, pos5, rem[0]);
        host.assert_tok(&rpt, 0, pos11, rem[1]);

        // Non-refresh step 1 reuses active bank with zero NVMe submission.
        let (sub_step1, pending_step1, reaped_step1) = run_lookahead_layer_loop(
            &mut sched,
            &mut pool,
            &mut host,
            4,
            1,
            total_tokens,
            &hidden,
        );
        assert_eq!(sub_step1, Vec::<usize>::new());
        assert_eq!(pending_step1, vec![0, 0, 0, 0]);
        assert!(reaped_step1.is_none());
        assert_eq!(sched.stats().refresh_reuses, 1);
    }

    #[test]
    fn qsa_lookahead_scheduler_none_overlay_falls_back_zero_overhead_and_cancel_drains() {
        let (n_pages, total_tokens) = (32usize, 32 * KV_PAGE_TOKENS);
        let (mut pool, mut host) = build_spilled_pool(n_pages);
        let mut disabled =
            QsaLookaheadScheduler::new(vec![3], L4WorkingSetConfig::default(), None).unwrap();
        assert!(!disabled.is_overlay_active());
        let out = disabled
            .on_trigger_layer(0, 0, total_tokens, Some(&[1.0; 4]), 2, None, &mut pool)
            .unwrap();
        assert_eq!(out, LookaheadTriggerOutcome::Disabled);
        assert_eq!(pool.pending_async_reads(), 0);
        assert_eq!(disabled.stats(), QsaLookaheadStats::default());

        // Submit async prefetch at layer 0, then cancel/drain on reset without reaping -> 0 leaks.
        let overlay = build_synthetic_overlay(3, n_pages, 4, &[6]);
        let mut sched =
            QsaLookaheadScheduler::new(vec![3], L4WorkingSetConfig::default(), Some(overlay))
                .unwrap();
        let trig = sched
            .on_trigger_layer(0, 0, total_tokens, Some(&[1.0; 4]), 1, None, &mut pool)
            .unwrap();
        assert!(matches!(trig, LookaheadTriggerOutcome::Submitted { .. }));
        assert!(pool.pending_async_reads() > 0);
        sched.reset(Some(&mut pool));
        assert_eq!(pool.pending_async_reads(), 0);
        assert_eq!(sched.in_flight_target_layer(), None);
        assert_eq!(sched.stats().cancellations, 1);

        // Pool APST keepalive activity tracker records I/O and spawns/drops cleanly.
        assert!(
            pool.io_activity_tracker()
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        );
        let enabled = pool
            .enable_apst_keepalive(xedeek_cpu_moe::ApstKeepaliveConfig {
                enabled: true,
                interval_ms: 500,
            })
            .unwrap();
        assert!(enabled);
        let mut h = host.planes_mut(0);
        let reap = sched.on_target_layer(3, 0, &mut pool, &mut h).unwrap();
        assert_eq!(reap, LookaheadReapOutcome::NoPrefetchInFlight);
    }

    #[test]
    fn l4_working_set_reentrant_freeze_suppresses_refresh_swap_and_preserves_rollback() {
        let (n_pages, total_tokens) = (32usize, 32 * KV_PAGE_TOKENS);
        let (mut pool, mut host) = build_spilled_pool(n_pages);
        let overlay = build_synthetic_overlay(3, n_pages, 4, &[5, 11]);
        let mut sched =
            QsaLookaheadScheduler::new(vec![3], L4WorkingSetConfig::default(), Some(overlay))
                .unwrap();
        let hidden = [1.0f32; 4];

        // Nested re-entrant freeze: depth 0 -> 1 -> 2 -> 1 (still frozen) -> 0 (unfrozen).
        assert_eq!(sched.working_set().working_set_freeze_depth(), 0);
        sched.working_set_mut().set_working_set_frozen(true);
        sched.working_set_mut().set_working_set_frozen(true);
        assert_eq!(sched.working_set().working_set_freeze_depth(), 2);
        assert!(sched.working_set().is_frozen());
        assert!(!sched.working_set().should_refresh(0, 0));
        assert!(sched
            .working_set_mut()
            .begin_stage_refresh(0, vec![5, 11])
            .is_err());

        // Trigger at layer 0 while frozen must reuse active bank with 0 NVMe reads.
        let trig_frozen = sched
            .on_trigger_layer(0, 0, total_tokens, Some(&hidden), 2, None, &mut pool)
            .unwrap();
        assert_eq!(
            trig_frozen,
            LookaheadTriggerOutcome::ReusedActiveBank { qsa_idx: 0 }
        );
        assert_eq!(pool.pending_async_reads(), 0);
        assert_eq!(sched.stats().triggers_fired, 0);

        // Speculative rollback (`invalidate_from`) must preserve freeze nesting depth.
        sched.invalidate_from(total_tokens - 64, Some(&mut pool));
        assert_eq!(sched.working_set().working_set_freeze_depth(), 2);

        // Unwind one level: depth == 1, still frozen!
        sched.working_set_mut().set_working_set_frozen(false);
        assert_eq!(sched.working_set().working_set_freeze_depth(), 1);
        assert!(sched.working_set().is_frozen());
        assert!(!sched.working_set().should_refresh(0, 0));

        // Unwind final level: depth == 0 -> refresh & double-buffer bank swap resume normally.
        sched.working_set_mut().set_working_set_frozen(false);
        assert_eq!(sched.working_set().working_set_freeze_depth(), 0);
        assert!(!sched.working_set().is_frozen());
        assert!(sched.working_set().should_refresh(0, 0));
        let trig_live = sched
            .on_trigger_layer(0, 0, total_tokens - 64, Some(&hidden), 2, None, &mut pool)
            .unwrap();
        assert!(matches!(
            trig_live,
            LookaheadTriggerOutcome::Submitted { .. }
        ));
        let mut h = host.planes_mut(0);
        let reaped = sched.on_target_layer(3, 0, &mut pool, &mut h).unwrap();
        assert!(matches!(
            reaped,
            LookaheadReapOutcome::ReapedAndSwapped {
                new_active_bank: BankId::BankB,
                ..
            }
        ));
    }
}
