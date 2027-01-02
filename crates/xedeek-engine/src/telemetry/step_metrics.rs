//! Zero-overhead per-request step waterfall, 5-medium hardware cost, and delta residency tracker.

use std::time::{Duration, Instant};

use crate::policy::ExpertResidencyTracker;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_gpu::L0Counters;
use xedeek_runtime::api::GenMetrics;
use xedeek_runtime::telemetry::{
    compute_submit_gap_ms, global_host_prober, HardwareCostMetrics, RequestResourceSnapshot,
};

/// Hit/miss counters for Layer-1 PLE N-gram cache lookups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleCacheStats {
    /// Total row fetches.
    pub lookups: u64,
    /// Cache hits.
    pub hits: u64,
}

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
    #[expect(
        clippy::too_many_arguments,
        reason = "public load-time byte-geometry constructor called from flash_next_actor"
    )]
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
        let (n_kv_l, hd) = (
            (cfg.num_full_attn_layers() as usize).max(1) as u64,
            cfg.head_dim as usize,
        );
        let per_ht = KvQ4G32Spec::kv_bytes_per_head_token(kv_quant, hd) as u64;
        let total_hot_slots: u64 = layer_hot_caps.iter().map(|&c| u64::from(c)).sum();
        Self {
            expert_bytes,
            trunk_pass_bytes: weight_vram_bytes.saturating_sub(total_hot_slots * expert_bytes),
            gdn_state_rw_bytes,
            kv_bytes_per_tok: n_kv_l * u64::from(cfg.num_key_value_heads) * per_ht,
            qsa_vram_cap_tokens,
            qsa_budget: (cfg.mixer.qsa_budget as usize).max(1),
            embed_bytes_per_tok: u64::from(cfg.hidden_size) * 2,
            ple_row_bytes,
            n_layers: cfg.num_hidden_layers as usize,
            total_hot_slots,
        }
    }
}

pub(crate) fn capture_residency(tracker: &ExpertResidencyTracker, n_layers: usize) -> [u64; 10] {
    let mut a = [0u64; 10];
    for l in 0..n_layers {
        if let Ok(s) = tracker.stats(l as u32) {
            for (d, v) in a.iter_mut().zip([
                s.vram_hits,
                s.total_routed,
                s.decode_vram_hits,
                s.decode_routed,
                s.prefill_vram_hits,
                s.prefill_routed,
                s.prefill_promotions,
                s.decode_promotions,
                s.evicted_promoted_count,
                s.evicted_promoted_hits_sum,
            ]) {
                *d += v;
            }
        }
    }
    a
}

#[inline]
const fn apportion_u64(val: u64, bi: usize, b: usize) -> u64 {
    let b64 = if b == 0 { 1 } else { b as u64 };
    (val / b64) + if (bi as u64) < (val % b64) { 1 } else { 0 }
}

#[inline]
fn proc_cycle_deltas(b: &RequestResourceSnapshot, a: &RequestResourceSnapshot) -> [(u64, u64); 2] {
    [
        (
            b.ccs_cycles,
            b.ccs_total_cycles,
            a.ccs_cycles,
            a.ccs_total_cycles,
        ),
        (
            b.bcs_cycles,
            b.bcs_total_cycles,
            a.bcs_cycles,
            a.bcs_total_cycles,
        ),
    ]
    .map(|(c0, t0, c1, t1)| match (c0, t0, c1, t1) {
        (Some(c0), Some(t0), Some(c1), Some(t1)) => (c1.saturating_sub(c0), t1.saturating_sub(t0)),
        _ => (0, 0),
    })
}

#[inline]
fn ratio_or(num: u64, denom: u64, empty: f64) -> f64 {
    if denom > 0 {
        num as f64 / denom as f64
    } else {
        empty
    }
}

#[inline]
fn unit_ratio(num: u64, denom: u64) -> f64 {
    if denom > 0 {
        (num as f64 / denom as f64).clamp(0.0, 1.0)
    } else {
        -1.0
    }
}

/// Point-in-time snapshot of global residency, L0, PLE, and `/proc` counters.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepResourceSnapshot {
    residency: [u64; 10],
    l0: L0Counters,
    ple: PleCacheStats,
    proc: RequestResourceSnapshot,
}

impl StepResourceSnapshot {
    fn capture(residency: [u64; 10], l0: L0Counters, ple: PleCacheStats) -> Self {
        Self::capture_with_proc(residency, l0, ple, global_host_prober().snapshot_request())
    }
    pub(crate) fn capture_with_proc(
        residency: [u64; 10],
        l0: L0Counters,
        ple: PleCacheStats,
        proc: RequestResourceSnapshot,
    ) -> Self {
        Self {
            residency,
            l0,
            ple,
            proc,
        }
    }
}

/// Complete single-step delta (global resource deltas + per-step tracker counters).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepDelta {
    counters: StepCountersDelta,
    residency_d: [u64; 10],
    l0_d: L0Counters,
    ple_misses: u64,
    proc_hw: HardwareCostMetrics,
    cycles_d: [(u64, u64); 2],
}

impl StepDelta {
    pub(crate) fn between(
        before: &StepResourceSnapshot,
        after: &StepResourceSnapshot,
        proc_pair: Option<(&RequestResourceSnapshot, &RequestResourceSnapshot)>,
        counters: StepCountersDelta,
    ) -> Self {
        let lookups = after.ple.lookups.saturating_sub(before.ple.lookups);
        let hits = after.ple.hits.saturating_sub(before.ple.hits);
        let (p0, p1) = proc_pair.unwrap_or((&before.proc, &after.proc));
        Self {
            counters,
            residency_d: core::array::from_fn(|i| {
                after.residency[i].saturating_sub(before.residency[i])
            }),
            l0_d: after.l0.delta_since(&before.l0),
            ple_misses: lookups.saturating_sub(hits),
            proc_hw: p1.delta_since(p0),
            cycles_d: proc_cycle_deltas(p0, p1),
        }
    }
}

/// Per-step counter delta extracted from `model.step_tracker` after a single GPU step.
/// `ns`: `[route_wait, cpu_cold, lm_head, commit]`.
/// `cnt`: `[dec_cold_b, batch_vis, batch_uniq, cold_l, cpu_dom_l, pre_cold_b, pre_cold_vis, pre_hot, dec_hot, trunk, draft, kv_read, embed, kv_restore]`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StepCountersDelta {
    ns: [u64; 4],
    cnt: [u64; 14],
}

/// Single per-step counter, latency, or resource observation recorded on [`EngineStepTracker`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum StepEvent<'a> {
    RouteWait(Duration),
    CpuCold(Duration),
    LmHead(Duration),
    Commit(Duration),
    EmbedRead(u64),
    KvRestore(u64),
    DraftPass,
    AcceptLen(usize),
    CpuDominance(bool),
    FirstToken,
    StepEmitted,
    GpuPass(&'a PrecomputedStepBytes, usize),
    PrefillUntracked(&'a PrecomputedStepBytes, usize, usize),
    ProcDelta(
        &'a RequestResourceSnapshot,
        &'a RequestResourceSnapshot,
        usize,
        usize,
    ),
    Moe(bool, bool, [u64; 3], u64),
}

/// Per-request non-atomic step accumulator owned by `LoadedModel` (`B == 1`) and per-slot (`B >= 2`).
#[derive(Debug, Default)]
pub(crate) struct EngineStepTracker {
    live_start: Option<StepResourceSnapshot>,
    live_ns: [u64; 4],
    live_cnt: [u64; 14],
    step_latencies_ms: Vec<f32>,
    last_emit_instant: Option<Instant>,
    accept_len_hist: [u64; 9],
    acc: StepCountersDelta,
    acc_res: [u64; 10],
    acc_decode_routed_ext: u64,
    acc_total_routed_ext: u64,
    acc_l0_waits: (u64, u64),
    acc_cycles: [(u64, u64); 2],
    acc_hw: HardwareCostMetrics,
}

impl EngineStepTracker {
    /// Starts a fresh request (`resume_proc = None`) or resumes a live window with `Some(proc)`.
    pub(crate) fn start_live_window(
        &mut self,
        residency: [u64; 10],
        l0: L0Counters,
        ple: PleCacheStats,
        resume_proc: Option<RequestResourceSnapshot>,
    ) {
        if let Some(proc) = resume_proc {
            (self.live_ns, self.live_cnt) = ([0; 4], [0; 14]);
            self.live_start = Some(StepResourceSnapshot::capture_with_proc(
                residency, l0, ple, proc,
            ));
            return;
        }
        let mut lat = std::mem::take(&mut self.step_latencies_ms);
        lat.clear();
        *self = Self {
            live_start: Some(StepResourceSnapshot::capture(residency, l0, ple)),
            step_latencies_ms: lat,
            ..Self::default()
        };
    }

    #[inline]
    pub(crate) fn has_proc_sample(&self) -> bool {
        self.acc_cycles[0].1 > 0 || self.acc_hw.gpu_joules > 0.0 || self.acc_hw.cpu_utime_ms > 0.0
    }

    fn add_proc_hw(&mut self, hw: &HardwareCostMetrics, cyc: [(u64, u64); 2], bi: usize, b: usize) {
        let (sh, inv_b) = (|v| apportion_u64(v, bi, b), 1.0 / (b as f64));
        self.acc_hw.nvme_read_bytes += sh(hw.nvme_read_bytes);
        self.acc_hw.nvme_write_bytes += sh(hw.nvme_write_bytes);
        self.acc_hw.majflt += sh(hw.majflt);
        self.acc_hw.cpu_nivcsw += sh(hw.cpu_nivcsw);
        self.acc_hw.gpu_joules += hw.gpu_joules * inv_b;
        self.acc_hw.cpu_utime_ms += hw.cpu_utime_ms * inv_b;
        self.acc_hw.cpu_stime_ms += hw.cpu_stime_ms * inv_b;
        for (dst, d) in self.acc_cycles.iter_mut().zip(cyc) {
            *dst = (dst.0 + d.0, dst.1 + d.1);
        }
    }

    pub(crate) fn flush_live_window(
        &mut self,
        bytes: &PrecomputedStepBytes,
        residency: [u64; 10],
        l0: L0Counters,
        ple: PleCacheStats,
        draft_vram_bytes: u64,
        prompt_new_tokens: usize,
    ) -> Option<RequestResourceSnapshot> {
        let start = self.live_start.take()?;
        let end = StepResourceSnapshot::capture(residency, l0, ple);
        let delta = StepDelta::between(&start, &end, None, self.take_step_counters());
        self.record_delta_inner(
            &delta,
            bytes,
            draft_vram_bytes,
            (0, 1),
            (true, true),
            (prompt_new_tokens as u64).div_ceil(4096).max(1),
        );
        Some(end.proc)
    }

    /// Records one per-step counter, latency, or resource observation into the active window.
    #[inline]
    pub(crate) fn record(&mut self, ev: StepEvent<'_>) {
        match ev {
            StepEvent::RouteWait(d) => self.live_ns[0] += d.as_nanos() as u64,
            StepEvent::CpuCold(d) => self.live_ns[1] += d.as_nanos() as u64,
            StepEvent::LmHead(d) => self.live_ns[2] += d.as_nanos() as u64,
            StepEvent::Commit(d) => self.live_ns[3] += d.as_nanos() as u64,
            StepEvent::EmbedRead(b) => self.live_cnt[12] += b,
            StepEvent::KvRestore(b) => self.live_cnt[13] += b,
            StepEvent::DraftPass => self.live_cnt[10] += 1,
            StepEvent::AcceptLen(n) => self.accept_len_hist[n.min(8)] += 1,
            StepEvent::CpuDominance(dom) => {
                self.live_cnt[3] += 1;
                self.live_cnt[4] += u64::from(dom);
            }
            StepEvent::FirstToken => self.last_emit_instant = Some(Instant::now()),
            StepEvent::StepEmitted => {
                let now = Instant::now();
                if let Some(prev) = self.last_emit_instant {
                    self.step_latencies_ms
                        .push((now.duration_since(prev).as_secs_f64() * 1000.0) as f32);
                }
                self.last_emit_instant = Some(now);
            }
            StepEvent::GpuPass(bytes, pos) => {
                self.live_cnt[9] += 1;
                self.live_cnt[11] +=
                    ((pos + 1).min(bytes.qsa_budget) as u64) * bytes.kv_bytes_per_tok;
            }
            StepEvent::PrefillUntracked(bytes, cached, new_tok) => {
                self.account_prefill_untracked_inner(bytes, cached, new_tok);
            }
            StepEvent::ProcDelta(before, after, bi, b) => {
                self.add_proc_hw(
                    &after.delta_since(before),
                    proc_cycle_deltas(before, after),
                    bi,
                    b.max(1),
                );
            }
            StepEvent::Moe(decode, verify, [hot, cold, visits], expert_bytes) => {
                if decode {
                    self.live_cnt[8] += hot;
                    self.live_cnt[0] += cold * expert_bytes;
                } else {
                    self.live_cnt[7] += hot;
                    self.live_cnt[5] += cold * expert_bytes;
                    self.live_cnt[6] += visits;
                }
                if verify && cold > 0 {
                    self.live_cnt[1] += visits;
                    self.live_cnt[2] += cold;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn take_step_counters(&mut self) -> StepCountersDelta {
        StepCountersDelta {
            ns: std::mem::take(&mut self.live_ns),
            cnt: std::mem::take(&mut self.live_cnt),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "cross-module step telemetry recorder called from flash_next_actor"
    )]
    pub(crate) fn record_step_delta(
        &mut self,
        delta: &StepDelta,
        bytes: &PrecomputedStepBytes,
        draft_vram_bytes: u64,
        bi: usize,
        b: usize,
        is_prefill_step: bool,
        prefill_chunk_tokens: usize,
    ) {
        let wins = (prefill_chunk_tokens as u64).div_ceil(4096).max(1);
        self.record_delta_inner(
            delta,
            bytes,
            draft_vram_bytes,
            (bi, b),
            (is_prefill_step, !is_prefill_step),
            wins,
        );
    }

    fn record_delta_inner(
        &mut self,
        delta: &StepDelta,
        bytes: &PrecomputedStepBytes,
        draft_vram_bytes: u64,
        (bi, b): (usize, usize),
        (inc_prefill, inc_decode): (bool, bool),
        lbl_wins: u64,
    ) {
        let b_eff = b.max(1);
        let sh = |v| apportion_u64(v, bi, b_eff);
        let (c, d) = (&delta.counters.cnt, delta.residency_d);
        for (dst, v) in self.acc.ns.iter_mut().zip(delta.counters.ns) {
            *dst += v;
        }
        for (dst, &v) in self.acc.cnt[..5].iter_mut().zip(&c[..5]) {
            *dst += v;
        }
        self.acc_l0_waits.0 += delta.l0_d.event_waits;
        self.acc_l0_waits.1 += delta.l0_d.event_futex_fallbacks;
        for i in [0, 1, 8, 9] {
            self.acc_res[i] += d[i];
        }
        if inc_decode {
            for (i, v) in [(2, d[2]), (3, d[3]), (7, sh(d[7]))] {
                self.acc_res[i] += v;
            }
            self.acc_decode_routed_ext += sh(d[3]);
        }
        if inc_prefill {
            for (i, v) in [(4, d[4]), (5, d[5]), (6, sh(d[6]))] {
                self.acc_res[i] += v;
            }
        }
        self.acc_total_routed_ext += sh(d[1]);
        self.add_proc_hw(&delta.proc_hw, delta.cycles_d, bi, b_eff);
        self.acc_hw.pcie_h2d_bytes += sh(delta.l0_d.h2d_bytes);
        self.acc_hw.pcie_d2h_bytes += sh(delta.l0_d.d2h_bytes);

        let mut ddr5 = c[0] + c[5] + delta.ple_misses * bytes.ple_row_bytes + c[12] + c[13];
        let mut p_hot = 0;
        if inc_prefill {
            ddr5 += d[5].saturating_sub(d[4]).saturating_sub(c[6]) * bytes.expert_bytes;
            p_hot = d[4]
                .saturating_sub(c[7])
                .min(bytes.total_hot_slots * lbl_wins);
        }
        let vram = c[9] * (bytes.trunk_pass_bytes + bytes.gdn_state_rw_bytes)
            + (c[8] + c[7] + p_hot) * bytes.expert_bytes
            + c[11]
            + c[10] * draft_vram_bytes;
        self.acc_hw.ddr5_read_bytes += sh(ddr5);
        self.acc_hw.vram_read_bytes += sh(vram);
        self.acc.cnt[9] += sh(c[9]);
        self.acc.cnt[12] += sh(c[12]);
    }

    fn account_prefill_untracked_inner(
        &mut self,
        bytes: &PrecomputedStepBytes,
        cached_tokens: usize,
        new_tokens: usize,
    ) {
        let exp_emb = (new_tokens as u64) * bytes.embed_bytes_per_tok;
        let passes = (new_tokens as u64).div_ceil(4096).max(1);
        let kv_toks = (cached_tokens + new_tokens / 2).min(bytes.qsa_vram_cap_tokens.max(1)) as u64;
        let lbl_kv = passes * kv_toks * bytes.kv_bytes_per_tok;
        if self.live_start.is_some() {
            self.live_cnt[12] = self.live_cnt[12].max(exp_emb);
            if self.live_cnt[9] == 0 && new_tokens > 0 {
                (self.live_cnt[9], self.live_cnt[11]) = (passes, self.live_cnt[11] + lbl_kv);
            }
            return;
        }
        if self.acc.cnt[12] < exp_emb {
            self.acc_hw.ddr5_read_bytes += exp_emb - self.acc.cnt[12];
            self.acc.cnt[12] = exp_emb;
        }
        if self.acc.cnt[9] == 0 && new_tokens > 0 {
            self.acc.cnt[9] = passes;
            self.acc_hw.vram_read_bytes +=
                passes * (bytes.trunk_pass_bytes + bytes.gdn_state_rw_bytes) + lbl_kv;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "populates GenMetrics from live+committed request counters"
    )]
    pub(crate) fn finish_into_metrics(
        &mut self,
        m: &mut GenMetrics,
        bytes: &PrecomputedStepBytes,
        residency: [u64; 10],
        l0_end: L0Counters,
        ple: PleCacheStats,
        draft_vram_bytes: u64,
        prompt_new_tokens: usize,
        rls_slope_ms: f64,
    ) {
        let _ = self.flush_live_window(
            bytes,
            residency,
            l0_end,
            ple,
            draft_vram_bytes,
            prompt_new_tokens,
        );
        let (res, c) = (self.acc_res, self.acc.cnt);
        let [route_ms, cold_ms, lm_ms, commit_ms] = self.acc.ns.map(|ns| (ns as f64) * 1e-6);
        (
            m.vram_hit_rate,
            m.decode_vram_hit_rate,
            m.prefill_vram_hit_rate,
        ) = (
            ratio_or(res[0], res[1], -1.0),
            ratio_or(res[2], res[3], -1.0),
            ratio_or(res[4], res[5], -1.0),
        );
        (
            m.prefill_promotions,
            m.decode_promotions,
            m.adaptive_k_rls_slope_ms,
        ) = (res[6], res[7], rls_slope_ms);
        (m.route_wait_ms, m.cpu_cold_ms, m.lm_head_ms, m.commit_ms) =
            (route_ms, cold_ms, lm_ms, commit_ms);
        m.host_ram_gb_s = if cold_ms > 0.0 && c[0] > 0 {
            (c[0] as f64) / (cold_ms * 1e6)
        } else {
            0.0
        };
        // Residual telemetry bucket (`decode_ms - accounted_buckets`): absorbs any uninstrumented
        // GPU/host time rather than measuring pure CPU submission overhead.
        m.submit_gap_ms =
            compute_submit_gap_ms(m.decode_ms, route_ms, cold_ms, m.draft_ms, lm_ms, commit_ms);
        let dec_toks = m.generated.len().saturating_sub(1);
        let active = if self.acc_decode_routed_ext > 0 && dec_toks > 0 {
            Some((self.acc_decode_routed_ext, dec_toks))
        } else if self.acc_total_routed_ext > 0 {
            Some((
                self.acc_total_routed_ext,
                (prompt_new_tokens + m.generated.len()).max(1),
            ))
        } else {
            None
        };
        if let Some((num, toks)) = active.filter(|_| bytes.n_layers > 0) {
            m.mean_active_experts = (num as f64) / ((toks * bytes.n_layers) as f64);
        }

        let mut hw = self.acc_hw;
        hw.gpu_ccs_busy_ratio = unit_ratio(self.acc_cycles[0].0, self.acc_cycles[0].1);
        hw.gpu_bcs_busy_ratio = unit_ratio(self.acc_cycles[1].0, self.acc_cycles[1].1);
        hw.spin_wait_fallback_rate = unit_ratio(self.acc_l0_waits.1, self.acc_l0_waits.0);
        hw.cpu_dominated_layers_pct = if c[3] > 0 {
            ratio_or(c[4], c[3], 0.0) * 100.0
        } else {
            -1.0
        };
        hw.batch_cold_dedup_ratio = ratio_or(c[1], c[2], 0.0);
        hw.accept_len_hist = self.accept_len_hist;
        hw.eplb_hits_before_eviction = ratio_or(res[9], res[8], -1.0);
        if !self.step_latencies_ms.is_empty() {
            self.step_latencies_ms.sort_unstable_by(f32::total_cmp);
            let n = self.step_latencies_ms.len();
            hw.itl_p95_ms = f64::from(
                self.step_latencies_ms[(n * 95).div_ceil(100).saturating_sub(1).min(n - 1)],
            );
            hw.max_stall_ms = f64::from(self.step_latencies_ms[n - 1]);
        }
        m.hw = hw;
    }
}
