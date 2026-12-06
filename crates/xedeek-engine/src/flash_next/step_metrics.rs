//! Zero-overhead per-request step waterfall, 5-medium hardware cost, and delta residency tracker.

use crate::policy::ExpertResidencyTracker;
use std::time::{Duration, Instant};
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_l0::L0Counters;
use xedeek_runtime::api::GenMetrics;
use xedeek_runtime::telemetry::{
    compute_submit_gap_ms, global_host_prober, HardwareCostMetrics, RequestResourceSnapshot,
};

use crate::flash_next::prep::ple_real::RealPleCacheStats;

/// Minimum TTL between OS `/proc` + DRM `fdinfo` + `hwmon` snapshots for `B >= 2` slot boundaries.
pub(crate) const SLOT_PROC_CACHE_TTL: Duration = Duration::from_millis(250);

/// Model geometry byte constants computed once at model load time.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrecomputedStepBytes {
    /// Bytes per MoE expert (`gu_qw + gu_sc + dn_qw + dn_sc`).
    pub expert_bytes: u64,
    /// Resident trunk, LM-head, and PLE weights read from VRAM per full forward pass.
    pub trunk_pass_bytes: u64,
    /// Persistent GDN conv and recurrent state bytes read per forward pass.
    pub gdn_state_rw_bytes: u64,
    /// VRAM KV bytes per token across all QSA layers.
    pub kv_bytes_per_tok: u64,
    /// Maximum tokens held in VRAM QSA KV before host sparse spillover.
    pub qsa_vram_cap_tokens: usize,
    /// QSA sparse attention token budget (`qsa_budget`).
    pub qsa_budget: usize,
    /// Token embedding row size in bytes (`hidden_size * 2`).
    pub embed_bytes_per_tok: u64,
    /// Packed PLE table row size in bytes.
    pub ple_row_bytes: u64,
    /// Total hidden transformer layers.
    pub n_layers: usize,
    /// Total hot expert VRAM slots summed across all layers.
    pub total_hot_slots: u64,
}

impl PrecomputedStepBytes {
    /// Computes exact per-pass byte geometry from loaded model parameters.
    #[must_use]
    pub fn compute(
        cfg: &ModelConfig,
        kv_quant: KvQuantMode,
        weight_vram_bytes: u64,
        gdn_state_rw_bytes: u64,
        qsa_vram_cap_tokens: usize,
        layer_hot_caps: &[u32],
        expert_bytes: u64,
        ple_row_bytes: u64,
    ) -> Self {
        let num_kv_layers = (cfg.num_full_attn_layers() as usize).max(1) as u64;
        let num_kv_heads = u64::from(cfg.num_key_value_heads);
        let hd = cfg.head_dim as usize;
        let data_ht = KvQ4G32Spec::data_bytes_per_head_token(kv_quant, hd) as u64;
        let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(kv_quant, hd) as u64;
        let total_hot_slots: u64 = layer_hot_caps.iter().map(|&c| u64::from(c)).sum();
        Self {
            expert_bytes,
            trunk_pass_bytes: weight_vram_bytes.saturating_sub(total_hot_slots * expert_bytes),
            gdn_state_rw_bytes,
            kv_bytes_per_tok: 2 * num_kv_layers * num_kv_heads * (data_ht + scale_ht * 2),
            qsa_vram_cap_tokens,
            qsa_budget: (cfg.qsa_budget as usize).max(1),
            embed_bytes_per_tok: u64::from(cfg.hidden_size) * 2,
            ple_row_bytes,
            n_layers: cfg.num_hidden_layers as usize,
            total_hot_slots,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ResidencySnapshot([u64; 10]);

impl ResidencySnapshot {
    fn capture(tracker: &ExpertResidencyTracker, n_layers: usize) -> Self {
        let mut a = [0u64; 10];
        for l in 0..n_layers {
            if let Ok(st) = tracker.stats(l as u32) {
                a[0] += st.vram_hits;
                a[1] += st.total_routed;
                a[2] += st.decode_vram_hits;
                a[3] += st.decode_routed;
                a[4] += st.prefill_vram_hits;
                a[5] += st.prefill_routed;
                a[6] += st.prefill_promotions;
                a[7] += st.decode_promotions;
                a[8] += st.evicted_promoted_count;
                a[9] += st.evicted_promoted_hits_sum;
            }
        }
        Self(a)
    }
    fn delta_since(&self, start: &Self) -> [u64; 10] {
        core::array::from_fn(|i| self.0[i].saturating_sub(start.0[i]))
    }
}

/// Exact integer apportionment of `val` across `b` slots (`bi in 0..b`) so
/// `sum_{bi=0..b} apportion_u64(val, bi, b) == val`.
#[inline]
const fn apportion_u64(val: u64, bi: usize, b: usize) -> u64 {
    let b64 = if b == 0 { 1 } else { b as u64 };
    (val / b64) + if (bi as u64) < (val % b64) { 1 } else { 0 }
}

/// Point-in-time snapshot of global residency, L0, PLE, and `/proc` counters
/// used to capture per-step deltas without cross-slot overlap.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepResourceSnapshot {
    residency: ResidencySnapshot,
    l0: L0Counters,
    ple: RealPleCacheStats,
    proc: RequestResourceSnapshot,
}

impl StepResourceSnapshot {
    /// Captures live global residency, L0, PLE, and host `/proc` counters.
    pub(crate) fn capture(
        residency: &ExpertResidencyTracker,
        n_layers: usize,
        l0: L0Counters,
        ple: RealPleCacheStats,
    ) -> Self {
        Self::capture_with_proc(
            residency,
            n_layers,
            l0,
            ple,
            global_host_prober().snapshot_request(),
        )
    }

    /// Captures ONLY zero-syscall in-process counters (`residency`, `l0`, `ple`) without touching
    /// `/proc`, DRM `fdinfo`, or `hwmon` — used on every `B >= 2` decode step.
    pub(crate) fn capture_in_process(
        residency: &ExpertResidencyTracker,
        n_layers: usize,
        l0: L0Counters,
        ple: RealPleCacheStats,
    ) -> Self {
        Self::capture_with_proc(
            residency,
            n_layers,
            l0,
            ple,
            RequestResourceSnapshot::default(),
        )
    }

    /// Attaches an explicit [`RequestResourceSnapshot`] to an in-process snapshot.
    pub(crate) fn with_proc(mut self, proc: RequestResourceSnapshot) -> Self {
        self.proc = proc;
        self
    }

    /// Captures residency, L0, PLE, and an explicit [`RequestResourceSnapshot`] (deterministic tests).
    pub(crate) fn capture_with_proc(
        residency: &ExpertResidencyTracker,
        n_layers: usize,
        l0: L0Counters,
        ple: RealPleCacheStats,
        proc: RequestResourceSnapshot,
    ) -> Self {
        Self {
            residency: ResidencySnapshot::capture(residency, n_layers),
            l0,
            ple,
            proc,
        }
    }
}

/// Complete single-step delta (global resource deltas + per-step tracker counters).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepDelta {
    pub(crate) counters: StepCountersDelta,
    residency_d: [u64; 10],
    l0_d: L0Counters,
    ple_misses: u64,
    proc_hw: HardwareCostMetrics,
    ccs_cycles_d: u64,
    ccs_total_d: u64,
    bcs_cycles_d: u64,
    bcs_total_d: u64,
}

impl StepDelta {
    /// Builds a [`StepDelta`] between `before` and `after` plus the step's tracker counters.
    pub(crate) fn between(
        before: &StepResourceSnapshot,
        after: &StepResourceSnapshot,
        counters: StepCountersDelta,
    ) -> Self {
        let residency_d = after.residency.delta_since(&before.residency);
        let l0_d = after.l0.delta_since(&before.l0);
        let ple_misses = after
            .ple
            .lookups
            .saturating_sub(before.ple.lookups)
            .saturating_sub(after.ple.hits.saturating_sub(before.ple.hits));
        let proc_hw = after.proc.delta_since(&before.proc);
        let (ccs_cycles_d, ccs_total_d) = match (
            before.proc.ccs_cycles,
            before.proc.ccs_total_cycles,
            after.proc.ccs_cycles,
            after.proc.ccs_total_cycles,
        ) {
            (Some(c0), Some(t0), Some(c1), Some(t1)) => {
                (c1.saturating_sub(c0), t1.saturating_sub(t0))
            }
            _ => (0, 0),
        };
        let (bcs_cycles_d, bcs_total_d) = match (
            before.proc.bcs_cycles,
            before.proc.bcs_total_cycles,
            after.proc.bcs_cycles,
            after.proc.bcs_total_cycles,
        ) {
            (Some(c0), Some(t0), Some(c1), Some(t1)) => {
                (c1.saturating_sub(c0), t1.saturating_sub(t0))
            }
            _ => (0, 0),
        };
        Self {
            counters,
            residency_d,
            l0_d,
            ple_misses,
            proc_hw,
            ccs_cycles_d,
            ccs_total_d,
            bcs_cycles_d,
            bcs_total_d,
        }
    }
}

/// Per-step counter delta extracted from `model.step_tracker` after a single GPU step
/// and merged into each participating slot's [`EngineStepTracker`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepCountersDelta {
    pub(crate) route_wait_ns: u64,
    pub(crate) cpu_cold_ns: u64,
    pub(crate) lm_head_ns: u64,
    pub(crate) commit_ns: u64,
    pub(crate) decode_cold_moe_bytes: u64,
    pub(crate) prefill_cold_moe_bytes: u64,
    pub(crate) tracked_prefill_cold_visits: u64,
    pub(crate) tracked_prefill_hot_unique: u64,
    pub(crate) decode_hot_unique: u64,
    pub(crate) batch_cold_visits: u64,
    pub(crate) batch_cold_unique: u64,
    pub(crate) cold_moe_layers: u64,
    pub(crate) cpu_dominated_layers: u64,
    pub(crate) trunk_passes: u64,
    pub(crate) draft_passes: u64,
    pub(crate) kv_read_bytes: u64,
    pub(crate) embed_read_bytes: u64,
    pub(crate) ddr5_kv_restore_bytes: u64,
}

/// Per-request non-atomic step accumulator owned by `LoadedModel` (for `B == 1`)
/// and per-slot inside `RunnerState` (for `B >= 2` continuous batching).
#[derive(Debug, Default)]
pub(crate) struct EngineStepTracker {
    /// Active single-request live baseline (`Some` for `B == 1`, `None` for per-step batched slots).
    live_start: Option<StepResourceSnapshot>,
    /// Live per-step / single-request accumulators (written directly by `decode.rs` / `spec_decode.rs`).
    route_wait_ns: u64,
    cpu_cold_ns: u64,
    lm_head_ns: u64,
    commit_ns: u64,
    step_latencies_ms: Vec<f32>,
    last_emit_instant: Option<Instant>,
    decode_cold_moe_bytes: u64,
    prefill_cold_moe_bytes: u64,
    tracked_prefill_cold_visits: u64,
    tracked_prefill_hot_unique: u64,
    decode_hot_unique: u64,
    batch_cold_visits: u64,
    batch_cold_unique: u64,
    cold_moe_layers: u64,
    cpu_dominated_layers: u64,
    accept_len_hist: [u64; 9],
    trunk_passes: u64,
    draft_passes: u64,
    kv_read_bytes: u64,
    embed_read_bytes: u64,
    ddr5_kv_restore_bytes: u64,

    /// Committed per-step totals (accumulated via [`Self::record_step_delta`] or [`Self::flush_live_window`]).
    acc_route_wait_ns: u64,
    acc_cpu_cold_ns: u64,
    acc_lm_head_ns: u64,
    acc_commit_ns: u64,
    acc_ddr5_bw_cold_bytes: u64,
    acc_batch_cold_visits: u64,
    acc_batch_cold_unique: u64,
    acc_cold_moe_layers: u64,
    acc_cpu_dominated_layers: u64,
    acc_total_vram_hits: u64,
    acc_total_routed_rate: u64,
    acc_decode_vram_hits: u64,
    acc_decode_routed_rate: u64,
    acc_prefill_vram_hits: u64,
    acc_prefill_routed_rate: u64,
    acc_prefill_promotions: u64,
    acc_decode_promotions: u64,
    acc_decode_routed_ext: u64,
    acc_total_routed_ext: u64,
    acc_evicted_promoted_count: u64,
    acc_evicted_promoted_hits_sum: u64,
    acc_l0_event_waits: u64,
    acc_l0_event_futex_fallbacks: u64,
    acc_ccs_cycles: u64,
    acc_ccs_total: u64,
    acc_bcs_cycles: u64,
    acc_bcs_total: u64,
    acc_trunk_passes: u64,
    acc_embed_read_bytes: u64,
    acc_hw: HardwareCostMetrics,
}

impl EngineStepTracker {
    /// Resets per-request accumulators and snapshots initial residency, L0, PLE, and `/proc` state.
    pub(crate) fn begin_request(
        &mut self,
        residency: &ExpertResidencyTracker,
        n_layers: usize,
        l0_start: L0Counters,
        ple_stats: RealPleCacheStats,
    ) {
        let mut lat = std::mem::take(&mut self.step_latencies_ms);
        lat.clear();
        *self = Self {
            live_start: Some(StepResourceSnapshot::capture(
                residency, n_layers, l0_start, ple_stats,
            )),
            step_latencies_ms: lat,
            ..Self::default()
        };
    }

    /// Initializes a clean per-slot tracker for `B >= 2` per-step delta accumulation (no overlapping global baseline).
    pub(crate) fn begin_slot() -> Self {
        Self::default()
    }

    /// Returns `true` if this tracker has already accumulated at least one non-empty OS/GPU `/proc` sample.
    #[inline]
    pub(crate) fn has_proc_sample(&self) -> bool {
        self.acc_ccs_total > 0 || self.acc_hw.gpu_joules > 0.0 || self.acc_hw.cpu_utime_ms > 0.0
    }

    /// Apportions an OS/GPU `/proc` delta `[before..after]` across `b` concurrently active slots
    /// (`bi in 0..b`) with exact `1/B` conservation for extensive counters and unsplit ratios for CCS/BCS.
    pub(crate) fn record_proc_delta(
        &mut self,
        before: &RequestResourceSnapshot,
        after: &RequestResourceSnapshot,
        bi: usize,
        b: usize,
    ) {
        let b_eff = b.max(1);
        let inv_b = 1.0 / (b_eff as f64);
        let hw = after.delta_since(before);
        self.acc_hw.nvme_read_bytes += apportion_u64(hw.nvme_read_bytes, bi, b_eff);
        self.acc_hw.nvme_write_bytes += apportion_u64(hw.nvme_write_bytes, bi, b_eff);
        self.acc_hw.majflt += apportion_u64(hw.majflt, bi, b_eff);
        self.acc_hw.cpu_nivcsw += apportion_u64(hw.cpu_nivcsw, bi, b_eff);
        self.acc_hw.gpu_joules += hw.gpu_joules * inv_b;
        self.acc_hw.cpu_utime_ms += hw.cpu_utime_ms * inv_b;
        self.acc_hw.cpu_stime_ms += hw.cpu_stime_ms * inv_b;
        if let (Some(c0), Some(t0), Some(c1), Some(t1)) = (
            before.ccs_cycles,
            before.ccs_total_cycles,
            after.ccs_cycles,
            after.ccs_total_cycles,
        ) {
            self.acc_ccs_cycles += c1.saturating_sub(c0);
            self.acc_ccs_total += t1.saturating_sub(t0);
        }
        if let (Some(c0), Some(t0), Some(c1), Some(t1)) = (
            before.bcs_cycles,
            before.bcs_total_cycles,
            after.bcs_cycles,
            after.bcs_total_cycles,
        ) {
            self.acc_bcs_cycles += c1.saturating_sub(c0);
            self.acc_bcs_total += t1.saturating_sub(t0);
        }
    }

    /// Re-baselines the live window snapshot when resuming `B == 1` after a `B >= 2` interval,
    /// reusing `proc_now` without overlap or extra syscalls.
    pub(crate) fn resume_live_window_with_proc(
        &mut self,
        residency: &ExpertResidencyTracker,
        n_layers: usize,
        l0_now: L0Counters,
        ple_now: RealPleCacheStats,
        proc_now: RequestResourceSnapshot,
    ) {
        self.clear_step_counters();
        self.live_start = Some(StepResourceSnapshot::capture_with_proc(
            residency, n_layers, l0_now, ple_now, proc_now,
        ));
    }

    /// Flushes the active `B == 1` live window `[live_start..now]` into committed totals and clears `live_start`.
    /// Returns the end `/proc` snapshot when a live window was flushed.
    pub(crate) fn flush_live_window(
        &mut self,
        bytes: &PrecomputedStepBytes,
        residency: &ExpertResidencyTracker,
        l0_now: L0Counters,
        ple_now: RealPleCacheStats,
        dflash2_vram_bytes: u64,
        prompt_new_tokens: usize,
    ) -> Option<RequestResourceSnapshot> {
        let start = self.live_start.take()?;
        let end = StepResourceSnapshot::capture(residency, bytes.n_layers, l0_now, ple_now);
        let counters = self.take_step_counters();
        let delta = StepDelta::between(&start, &end, counters);
        let lbl_wins = (prompt_new_tokens as u64).div_ceil(4096).max(1);
        self.record_step_delta_inner(
            &delta,
            bytes,
            dflash2_vram_bytes,
            0,
            1,
            true,
            true,
            lbl_wins,
        );
        Some(end.proc)
    }

    #[inline]
    pub(crate) fn record_route_wait(&mut self, d: Duration) {
        self.route_wait_ns += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_cpu_cold(&mut self, d: Duration) {
        self.cpu_cold_ns += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_lm_head(&mut self, d: Duration) {
        self.lm_head_ns += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_commit(&mut self, d: Duration) {
        self.commit_ns += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_draft_pass(&mut self) {
        self.draft_passes += 1;
    }
    #[inline]
    pub(crate) fn record_embed_read(&mut self, bytes: u64) {
        self.embed_read_bytes += bytes;
    }
    #[inline]
    pub(crate) fn record_kv_restore(&mut self, bytes: u64) {
        self.ddr5_kv_restore_bytes += bytes;
    }
    #[inline]
    pub(crate) fn record_cpu_dominance(&mut self, cpu_dom: bool) {
        self.cold_moe_layers += 1;
        if cpu_dom {
            self.cpu_dominated_layers += 1;
        }
    }
    #[inline]
    pub(crate) fn record_accept_len(&mut self, accepted: usize) {
        self.accept_len_hist[accepted.min(8)] += 1;
    }
    #[inline]
    pub(crate) fn mark_first_token(&mut self) {
        self.last_emit_instant = Some(Instant::now());
    }
    #[inline]
    pub(crate) fn mark_step_emitted(&mut self) {
        let now = Instant::now();
        if let Some(prev) = self.last_emit_instant {
            self.step_latencies_ms
                .push((now.duration_since(prev).as_secs_f64() * 1000.0) as f32);
        }
        self.last_emit_instant = Some(now);
    }
    #[inline]
    pub(crate) fn record_gpu_pass(&mut self, bytes: &PrecomputedStepBytes, pos: usize) {
        self.trunk_passes += 1;
        let attended = if pos >= bytes.qsa_budget {
            bytes.qsa_budget.min(pos + 1)
        } else {
            pos + 1
        };
        self.kv_read_bytes += (attended as u64) * bytes.kv_bytes_per_tok;
    }
    #[inline]
    pub(crate) fn record_moe_step(
        &mut self,
        is_decode: bool,
        is_batch_verify: bool,
        unique_hot: u64,
        unique_cold: u64,
        cold_visits: u64,
        expert_bytes: u64,
    ) {
        if is_decode {
            self.decode_hot_unique += unique_hot;
            self.decode_cold_moe_bytes += unique_cold * expert_bytes;
        } else {
            self.tracked_prefill_hot_unique += unique_hot;
            self.prefill_cold_moe_bytes += unique_cold * expert_bytes;
            self.tracked_prefill_cold_visits += cold_visits;
        }
        if is_batch_verify && unique_cold > 0 {
            self.batch_cold_visits += cold_visits;
            self.batch_cold_unique += unique_cold;
        }
    }

    /// Zeroes per-step accumulators without disturbing committed totals, snapshots, or ITL samples.
    pub(crate) fn clear_step_counters(&mut self) {
        self.route_wait_ns = 0;
        self.cpu_cold_ns = 0;
        self.lm_head_ns = 0;
        self.commit_ns = 0;
        self.decode_cold_moe_bytes = 0;
        self.prefill_cold_moe_bytes = 0;
        self.tracked_prefill_cold_visits = 0;
        self.tracked_prefill_hot_unique = 0;
        self.decode_hot_unique = 0;
        self.batch_cold_visits = 0;
        self.batch_cold_unique = 0;
        self.cold_moe_layers = 0;
        self.cpu_dominated_layers = 0;
        self.trunk_passes = 0;
        self.draft_passes = 0;
        self.kv_read_bytes = 0;
        self.embed_read_bytes = 0;
        self.ddr5_kv_restore_bytes = 0;
    }

    /// Extracts and zeroes per-step accumulators recorded during a single GPU step.
    pub(crate) fn take_step_counters(&mut self) -> StepCountersDelta {
        let delta = StepCountersDelta {
            route_wait_ns: self.route_wait_ns,
            cpu_cold_ns: self.cpu_cold_ns,
            lm_head_ns: self.lm_head_ns,
            commit_ns: self.commit_ns,
            decode_cold_moe_bytes: self.decode_cold_moe_bytes,
            prefill_cold_moe_bytes: self.prefill_cold_moe_bytes,
            tracked_prefill_cold_visits: self.tracked_prefill_cold_visits,
            tracked_prefill_hot_unique: self.tracked_prefill_hot_unique,
            decode_hot_unique: self.decode_hot_unique,
            batch_cold_visits: self.batch_cold_visits,
            batch_cold_unique: self.batch_cold_unique,
            cold_moe_layers: self.cold_moe_layers,
            cpu_dominated_layers: self.cpu_dominated_layers,
            trunk_passes: self.trunk_passes,
            draft_passes: self.draft_passes,
            kv_read_bytes: self.kv_read_bytes,
            embed_read_bytes: self.embed_read_bytes,
            ddr5_kv_restore_bytes: self.ddr5_kv_restore_bytes,
        };
        self.clear_step_counters();
        delta
    }

    /// Records a single step's [`StepDelta`] into this slot's accumulator, apportioning
    /// extensive counts across `b` participating slots (`bi in 0..b`) while keeping
    /// intensive/wall-clock metrics unsplit.
    pub(crate) fn record_step_delta(
        &mut self,
        delta: &StepDelta,
        bytes: &PrecomputedStepBytes,
        dflash2_vram_bytes: u64,
        bi: usize,
        b: usize,
        is_prefill_step: bool,
        prefill_chunk_tokens: usize,
    ) {
        let lbl_wins = (prefill_chunk_tokens as u64).div_ceil(4096).max(1);
        self.record_step_delta_inner(
            delta,
            bytes,
            dflash2_vram_bytes,
            bi,
            b,
            is_prefill_step,
            !is_prefill_step,
            lbl_wins,
        );
    }

    fn record_step_delta_inner(
        &mut self,
        delta: &StepDelta,
        bytes: &PrecomputedStepBytes,
        dflash2_vram_bytes: u64,
        bi: usize,
        b: usize,
        include_prefill: bool,
        include_decode: bool,
        lbl_wins: u64,
    ) {
        let b_eff = b.max(1);
        let inv_b = 1.0 / (b_eff as f64);
        let c = &delta.counters;
        let [d_th, d_tr, d_dh, d_dr, d_ph, d_pr, d_pp, d_dp, d_ev_cnt, d_ev_hits] =
            delta.residency_d;

        // Intensive / step-wall metrics (unsplit per participating slot).
        self.acc_route_wait_ns += c.route_wait_ns;
        self.acc_cpu_cold_ns += c.cpu_cold_ns;
        self.acc_lm_head_ns += c.lm_head_ns;
        self.acc_commit_ns += c.commit_ns;
        self.acc_ddr5_bw_cold_bytes += c.decode_cold_moe_bytes;
        self.acc_batch_cold_visits += c.batch_cold_visits;
        self.acc_batch_cold_unique += c.batch_cold_unique;
        self.acc_cold_moe_layers += c.cold_moe_layers;
        self.acc_cpu_dominated_layers += c.cpu_dominated_layers;
        self.acc_l0_event_waits += delta.l0_d.event_waits;
        self.acc_l0_event_futex_fallbacks += delta.l0_d.event_futex_fallbacks;
        self.acc_evicted_promoted_count += d_ev_cnt;
        self.acc_evicted_promoted_hits_sum += d_ev_hits;
        self.acc_ccs_cycles += delta.ccs_cycles_d;
        self.acc_ccs_total += delta.ccs_total_d;
        self.acc_bcs_cycles += delta.bcs_cycles_d;
        self.acc_bcs_total += delta.bcs_total_d;

        // Rate numerators/denominators isolated by step kind.
        self.acc_total_vram_hits += d_th;
        self.acc_total_routed_rate += d_tr;
        if include_decode {
            self.acc_decode_vram_hits += d_dh;
            self.acc_decode_routed_rate += d_dr;
        }
        if include_prefill {
            self.acc_prefill_vram_hits += d_ph;
            self.acc_prefill_routed_rate += d_pr;
        }

        // Extensive residency & promotion counts (exact integer conservation across b slots).
        if include_prefill {
            self.acc_prefill_promotions += apportion_u64(d_pp, bi, b_eff);
        }
        if include_decode {
            self.acc_decode_promotions += apportion_u64(d_dp, bi, b_eff);
            self.acc_decode_routed_ext += apportion_u64(d_dr, bi, b_eff);
        }
        self.acc_total_routed_ext += apportion_u64(d_tr, bi, b_eff);

        // Extensive host/PCIe/DDR5/VRAM hardware cost metrics (exact conservation across b slots).
        self.acc_hw.nvme_read_bytes += apportion_u64(delta.proc_hw.nvme_read_bytes, bi, b_eff);
        self.acc_hw.nvme_write_bytes += apportion_u64(delta.proc_hw.nvme_write_bytes, bi, b_eff);
        self.acc_hw.majflt += apportion_u64(delta.proc_hw.majflt, bi, b_eff);
        self.acc_hw.cpu_nivcsw += apportion_u64(delta.proc_hw.cpu_nivcsw, bi, b_eff);
        self.acc_hw.gpu_joules += delta.proc_hw.gpu_joules * inv_b;
        self.acc_hw.cpu_utime_ms += delta.proc_hw.cpu_utime_ms * inv_b;
        self.acc_hw.cpu_stime_ms += delta.proc_hw.cpu_stime_ms * inv_b;
        self.acc_hw.pcie_h2d_bytes += apportion_u64(delta.l0_d.h2d_bytes, bi, b_eff);
        self.acc_hw.pcie_d2h_bytes += apportion_u64(delta.l0_d.d2h_bytes, bi, b_eff);

        let untracked_cold = if include_prefill {
            d_pr.saturating_sub(d_ph)
                .saturating_sub(c.tracked_prefill_cold_visits)
                * bytes.expert_bytes
        } else {
            0
        };
        let step_ddr5 = c.decode_cold_moe_bytes
            + c.prefill_cold_moe_bytes
            + untracked_cold
            + delta.ple_misses * bytes.ple_row_bytes
            + c.embed_read_bytes
            + c.ddr5_kv_restore_bytes;
        self.acc_hw.ddr5_read_bytes += apportion_u64(step_ddr5, bi, b_eff);

        let prefill_hot = if include_prefill {
            d_ph.saturating_sub(c.tracked_prefill_hot_unique)
                .min(bytes.total_hot_slots * lbl_wins)
        } else {
            0
        };
        let step_vram = c.trunk_passes * (bytes.trunk_pass_bytes + bytes.gdn_state_rw_bytes)
            + (c.decode_hot_unique + c.tracked_prefill_hot_unique + prefill_hot)
                * bytes.expert_bytes
            + c.kv_read_bytes
            + c.draft_passes * dflash2_vram_bytes;
        self.acc_hw.vram_read_bytes += apportion_u64(step_vram, bi, b_eff);

        self.acc_trunk_passes += apportion_u64(c.trunk_passes, bi, b_eff);
        self.acc_embed_read_bytes += apportion_u64(c.embed_read_bytes, bi, b_eff);
    }

    /// Accounts for LBL prefill passes/embeddings that bypass `stage_token_embeddings`.
    pub(crate) fn account_prefill_untracked(
        &mut self,
        bytes: &PrecomputedStepBytes,
        cached_tokens: usize,
        new_tokens: usize,
    ) {
        let expected_embed = (new_tokens as u64) * bytes.embed_bytes_per_tok;
        if self.live_start.is_some() {
            if self.embed_read_bytes < expected_embed {
                self.embed_read_bytes = expected_embed;
            }
            if self.trunk_passes == 0 && new_tokens > 0 {
                let lbl_passes = (new_tokens as u64).div_ceil(4096).max(1);
                self.trunk_passes += lbl_passes;
                let avg_att =
                    (cached_tokens + new_tokens / 2).min(bytes.qsa_vram_cap_tokens.max(1));
                self.kv_read_bytes += lbl_passes * (avg_att as u64) * bytes.kv_bytes_per_tok;
            }
        } else {
            if self.acc_embed_read_bytes < expected_embed {
                self.acc_hw.ddr5_read_bytes += expected_embed - self.acc_embed_read_bytes;
                self.acc_embed_read_bytes = expected_embed;
            }
            if self.acc_trunk_passes == 0 && new_tokens > 0 {
                let lbl_passes = (new_tokens as u64).div_ceil(4096).max(1);
                self.acc_trunk_passes += lbl_passes;
                let avg_att =
                    (cached_tokens + new_tokens / 2).min(bytes.qsa_vram_cap_tokens.max(1));
                self.acc_hw.vram_read_bytes += lbl_passes
                    * (bytes.trunk_pass_bytes + bytes.gdn_state_rw_bytes)
                    + lbl_passes * (avg_att as u64) * bytes.kv_bytes_per_tok;
            }
        }
    }

    /// Populates `GenMetrics` waterfall, per-request residency deltas, and `HardwareCostMetrics`.
    pub(crate) fn finish_into_metrics(
        &mut self,
        metrics: &mut GenMetrics,
        bytes: &PrecomputedStepBytes,
        residency: &ExpertResidencyTracker,
        l0_end: L0Counters,
        ple_stats: RealPleCacheStats,
        dflash2_vram_bytes: u64,
        prompt_new_tokens: usize,
        rls_slope_ms: f64,
    ) {
        let _ = self.flush_live_window(
            bytes,
            residency,
            l0_end,
            ple_stats,
            dflash2_vram_bytes,
            prompt_new_tokens,
        );

        metrics.vram_hit_rate = if self.acc_total_routed_rate > 0 {
            self.acc_total_vram_hits as f64 / self.acc_total_routed_rate as f64
        } else {
            -1.0
        };
        metrics.decode_vram_hit_rate = if self.acc_decode_routed_rate > 0 {
            self.acc_decode_vram_hits as f64 / self.acc_decode_routed_rate as f64
        } else {
            -1.0
        };
        metrics.prefill_vram_hit_rate = if self.acc_prefill_routed_rate > 0 {
            self.acc_prefill_vram_hits as f64 / self.acc_prefill_routed_rate as f64
        } else {
            -1.0
        };
        metrics.prefill_promotions = self.acc_prefill_promotions;
        metrics.decode_promotions = self.acc_decode_promotions;
        metrics.adaptive_k_rls_slope_ms = rls_slope_ms;
        metrics.route_wait_ms = (self.acc_route_wait_ns as f64) / 1_000_000.0;
        metrics.cpu_cold_ms = (self.acc_cpu_cold_ns as f64) / 1_000_000.0;
        metrics.lm_head_ms = (self.acc_lm_head_ns as f64) / 1_000_000.0;
        metrics.commit_ms = (self.acc_commit_ns as f64) / 1_000_000.0;
        metrics.ddr5_gb_s = if metrics.cpu_cold_ms > 0.0 && self.acc_ddr5_bw_cold_bytes > 0 {
            (self.acc_ddr5_bw_cold_bytes as f64) / (metrics.cpu_cold_ms * 1_000_000.0)
        } else {
            0.0
        };
        metrics.submit_gap_ms = compute_submit_gap_ms(
            metrics.decode_ms,
            metrics.route_wait_ms,
            metrics.cpu_cold_ms,
            metrics.draft_ms,
            metrics.lm_head_ms,
            metrics.commit_ms,
        );
        let decode_toks = metrics.generated.len().saturating_sub(1);
        if self.acc_decode_routed_ext > 0 && decode_toks > 0 && bytes.n_layers > 0 {
            metrics.mean_active_experts =
                (self.acc_decode_routed_ext as f64) / ((decode_toks * bytes.n_layers) as f64);
        } else if self.acc_total_routed_ext > 0 && bytes.n_layers > 0 {
            metrics.mean_active_experts = (self.acc_total_routed_ext as f64)
                / (((prompt_new_tokens + metrics.generated.len()).max(1) * bytes.n_layers) as f64);
        }

        let mut hw = self.acc_hw;
        hw.gpu_ccs_busy_ratio = if self.acc_ccs_total > 0 {
            (self.acc_ccs_cycles as f64 / self.acc_ccs_total as f64).clamp(0.0, 1.0)
        } else {
            -1.0
        };
        hw.gpu_bcs_busy_ratio = if self.acc_bcs_total > 0 {
            (self.acc_bcs_cycles as f64 / self.acc_bcs_total as f64).clamp(0.0, 1.0)
        } else {
            -1.0
        };
        hw.spin_wait_fallback_rate = if self.acc_l0_event_waits > 0 {
            (self.acc_l0_event_futex_fallbacks as f64 / self.acc_l0_event_waits as f64)
                .clamp(0.0, 1.0)
        } else {
            -1.0
        };
        hw.cpu_dominated_layers_pct = if self.acc_cold_moe_layers > 0 {
            (self.acc_cpu_dominated_layers as f64 / self.acc_cold_moe_layers as f64) * 100.0
        } else {
            -1.0
        };
        hw.batch_cold_dedup_ratio = if self.acc_batch_cold_unique > 0 {
            self.acc_batch_cold_visits as f64 / self.acc_batch_cold_unique as f64
        } else {
            0.0
        };
        hw.accept_len_hist = self.accept_len_hist;
        hw.eplb_hits_before_eviction = if self.acc_evicted_promoted_count > 0 {
            self.acc_evicted_promoted_hits_sum as f64 / self.acc_evicted_promoted_count as f64
        } else {
            -1.0
        };
        if !self.step_latencies_ms.is_empty() {
            self.step_latencies_ms.sort_unstable_by(f32::total_cmp);
            let n = self.step_latencies_ms.len();
            hw.itl_p95_ms = f64::from(
                self.step_latencies_ms[(n * 95).div_ceil(100).saturating_sub(1).min(n - 1)],
            );
            hw.max_stall_ms = f64::from(self.step_latencies_ms[n - 1]);
        }
        metrics.hw = hw;
    }
}
