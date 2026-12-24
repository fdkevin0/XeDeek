//! Zero-overhead per-request step waterfall, 5-medium hardware cost, and delta residency tracker.

use std::time::{Duration, Instant};

use crate::flash_next::prep::ple_table::PleCacheStats;
use crate::policy::ExpertResidencyTracker;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_l0::L0Counters;
use xedeek_runtime::api::GenMetrics;
use xedeek_runtime::telemetry::{
    compute_submit_gap_ms, global_host_prober, HardwareCostMetrics, RequestResourceSnapshot,
};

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
        let n_kv_l = (cfg.num_full_attn_layers() as usize).max(1) as u64;
        let hd = cfg.head_dim as usize;
        let per_ht = KvQ4G32Spec::data_bytes_per_head_token(kv_quant, hd) as u64
            + KvQ4G32Spec::scale_halves_per_head_token(kv_quant, hd) as u64 * 2;
        let total_hot_slots: u64 = layer_hot_caps.iter().map(|&c| u64::from(c)).sum();
        Self {
            expert_bytes,
            trunk_pass_bytes: weight_vram_bytes.saturating_sub(total_hot_slots * expert_bytes),
            gdn_state_rw_bytes,
            kv_bytes_per_tok: 2 * n_kv_l * u64::from(cfg.num_key_value_heads) * per_ht,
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
            if let Ok(s) = tracker.stats(l as u32) {
                let row = [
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
                ];
                for (dst, v) in a.iter_mut().zip(row) {
                    *dst += v;
                }
            }
        }
        Self(a)
    }
}

#[inline]
const fn apportion_u64(val: u64, bi: usize, b: usize) -> u64 {
    let b64 = if b == 0 { 1 } else { b as u64 };
    (val / b64) + if (bi as u64) < (val % b64) { 1 } else { 0 }
}

#[inline]
fn proc_cycle_deltas(
    b: &RequestResourceSnapshot,
    a: &RequestResourceSnapshot,
) -> ((u64, u64), (u64, u64)) {
    let diff =
        |c0: Option<u64>, t0: Option<u64>, c1: Option<u64>, t1: Option<u64>| match (c0, t0, c1, t1)
        {
            (Some(c0), Some(t0), Some(c1), Some(t1)) => {
                (c1.saturating_sub(c0), t1.saturating_sub(t0))
            }
            _ => (0, 0),
        };
    (
        diff(
            b.ccs_cycles,
            b.ccs_total_cycles,
            a.ccs_cycles,
            a.ccs_total_cycles,
        ),
        diff(
            b.bcs_cycles,
            b.bcs_total_cycles,
            a.bcs_cycles,
            a.bcs_total_cycles,
        ),
    )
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
    residency: ResidencySnapshot,
    l0: L0Counters,
    ple: PleCacheStats,
    proc: RequestResourceSnapshot,
}

impl StepResourceSnapshot {
    pub(crate) fn capture(
        r: &ExpertResidencyTracker,
        n: usize,
        l0: L0Counters,
        ple: PleCacheStats,
    ) -> Self {
        Self::capture_with_proc(r, n, l0, ple, global_host_prober().snapshot_request())
    }
    pub(crate) fn capture_in_process(
        r: &ExpertResidencyTracker,
        n: usize,
        l0: L0Counters,
        ple: PleCacheStats,
    ) -> Self {
        Self::capture_with_proc(r, n, l0, ple, RequestResourceSnapshot::default())
    }
    pub(crate) fn with_proc(mut self, proc: RequestResourceSnapshot) -> Self {
        self.proc = proc;
        self
    }
    pub(crate) fn capture_with_proc(
        r: &ExpertResidencyTracker,
        n: usize,
        l0: L0Counters,
        ple: PleCacheStats,
        proc: RequestResourceSnapshot,
    ) -> Self {
        Self {
            residency: ResidencySnapshot::capture(r, n),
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
    ccs_d: (u64, u64),
    bcs_d: (u64, u64),
}

impl StepDelta {
    pub(crate) fn between(
        before: &StepResourceSnapshot,
        after: &StepResourceSnapshot,
        counters: StepCountersDelta,
    ) -> Self {
        let lookups = after.ple.lookups.saturating_sub(before.ple.lookups);
        let hits = after.ple.hits.saturating_sub(before.ple.hits);
        let (ccs_d, bcs_d) = proc_cycle_deltas(&before.proc, &after.proc);
        let residency_d =
            core::array::from_fn(|i| after.residency.0[i].saturating_sub(before.residency.0[i]));
        Self {
            counters,
            residency_d,
            l0_d: after.l0.delta_since(&before.l0),
            ple_misses: lookups.saturating_sub(hits),
            proc_hw: after.proc.delta_since(&before.proc),
            ccs_d,
            bcs_d,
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

/// Per-request non-atomic step accumulator owned by `LoadedModel` (`B == 1`) and per-slot (`B >= 2`).
#[derive(Debug, Default)]
pub(crate) struct EngineStepTracker {
    live_start: Option<StepResourceSnapshot>,
    live_ns: [u64; 4],
    live_cnt: [u64; 14],
    step_latencies_ms: Vec<f32>,
    last_emit_instant: Option<Instant>,
    accept_len_hist: [u64; 9],
    acc_ns: [u64; 4],
    acc_cnt: [u64; 14],
    acc_res: [u64; 10],
    acc_decode_routed_ext: u64,
    acc_total_routed_ext: u64,
    acc_l0_waits: (u64, u64),
    acc_ccs: (u64, u64),
    acc_bcs: (u64, u64),
    acc_hw: HardwareCostMetrics,
}

impl EngineStepTracker {
    pub(crate) fn begin_request(
        &mut self,
        r: &ExpertResidencyTracker,
        n: usize,
        l0: L0Counters,
        ple: PleCacheStats,
    ) {
        let mut lat = std::mem::take(&mut self.step_latencies_ms);
        lat.clear();
        *self = Self {
            live_start: Some(StepResourceSnapshot::capture(r, n, l0, ple)),
            step_latencies_ms: lat,
            ..Self::default()
        };
    }

    pub(crate) fn begin_slot() -> Self {
        Self::default()
    }

    #[inline]
    pub(crate) fn has_proc_sample(&self) -> bool {
        self.acc_ccs.1 > 0 || self.acc_hw.gpu_joules > 0.0 || self.acc_hw.cpu_utime_ms > 0.0
    }

    fn add_proc_hw(
        &mut self,
        hw: &HardwareCostMetrics,
        ccs: (u64, u64),
        bcs: (u64, u64),
        bi: usize,
        b: usize,
    ) {
        let sh = |v| apportion_u64(v, bi, b);
        let inv_b = 1.0 / (b as f64);
        self.acc_hw.nvme_read_bytes += sh(hw.nvme_read_bytes);
        self.acc_hw.nvme_write_bytes += sh(hw.nvme_write_bytes);
        self.acc_hw.majflt += sh(hw.majflt);
        self.acc_hw.cpu_nivcsw += sh(hw.cpu_nivcsw);
        self.acc_hw.gpu_joules += hw.gpu_joules * inv_b;
        self.acc_hw.cpu_utime_ms += hw.cpu_utime_ms * inv_b;
        self.acc_hw.cpu_stime_ms += hw.cpu_stime_ms * inv_b;
        self.acc_ccs.0 += ccs.0;
        self.acc_ccs.1 += ccs.1;
        self.acc_bcs.0 += bcs.0;
        self.acc_bcs.1 += bcs.1;
    }

    pub(crate) fn record_proc_delta(
        &mut self,
        before: &RequestResourceSnapshot,
        after: &RequestResourceSnapshot,
        bi: usize,
        b: usize,
    ) {
        let (ccs, bcs) = proc_cycle_deltas(before, after);
        self.add_proc_hw(&after.delta_since(before), ccs, bcs, bi, b.max(1));
    }

    pub(crate) fn resume_live_window_with_proc(
        &mut self,
        r: &ExpertResidencyTracker,
        n: usize,
        l0: L0Counters,
        ple: PleCacheStats,
        proc: RequestResourceSnapshot,
    ) {
        self.clear_step_counters();
        self.live_start = Some(StepResourceSnapshot::capture_with_proc(r, n, l0, ple, proc));
    }

    pub(crate) fn flush_live_window(
        &mut self,
        bytes: &PrecomputedStepBytes,
        r: &ExpertResidencyTracker,
        l0: L0Counters,
        ple: PleCacheStats,
        dflash2_vram_bytes: u64,
        prompt_new_tokens: usize,
    ) -> Option<RequestResourceSnapshot> {
        let start = self.live_start.take()?;
        let end = StepResourceSnapshot::capture(r, bytes.n_layers, l0, ple);
        let delta = StepDelta::between(&start, &end, self.take_step_counters());
        let wins = (prompt_new_tokens as u64).div_ceil(4096).max(1);
        self.record_delta_inner(
            &delta,
            bytes,
            dflash2_vram_bytes,
            (0, 1),
            (true, true),
            wins,
        );
        Some(end.proc)
    }

    #[inline]
    pub(crate) fn record_route_wait(&mut self, d: Duration) {
        self.live_ns[0] += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_cpu_cold(&mut self, d: Duration) {
        self.live_ns[1] += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_lm_head(&mut self, d: Duration) {
        self.live_ns[2] += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_commit(&mut self, d: Duration) {
        self.live_ns[3] += d.as_nanos() as u64;
    }
    #[inline]
    pub(crate) fn record_draft_pass(&mut self) {
        self.live_cnt[10] += 1;
    }
    #[inline]
    pub(crate) fn record_embed_read(&mut self, bytes: u64) {
        self.live_cnt[12] += bytes;
    }
    #[inline]
    pub(crate) fn record_kv_restore(&mut self, bytes: u64) {
        self.live_cnt[13] += bytes;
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
    pub(crate) fn clear_step_counters(&mut self) {
        self.live_ns = [0; 4];
        self.live_cnt = [0; 14];
    }

    #[inline]
    pub(crate) fn take_step_counters(&mut self) -> StepCountersDelta {
        StepCountersDelta {
            ns: std::mem::take(&mut self.live_ns),
            cnt: std::mem::take(&mut self.live_cnt),
        }
    }

    #[inline]
    pub(crate) fn record_cpu_dominance(&mut self, cpu_dom: bool) {
        self.live_cnt[3] += 1;
        self.live_cnt[4] += u64::from(cpu_dom);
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
        self.live_cnt[9] += 1;
        self.live_cnt[11] += ((pos + 1).min(bytes.qsa_budget) as u64) * bytes.kv_bytes_per_tok;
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
            self.live_cnt[8] += unique_hot;
            self.live_cnt[0] += unique_cold * expert_bytes;
        } else {
            self.live_cnt[7] += unique_hot;
            self.live_cnt[5] += unique_cold * expert_bytes;
            self.live_cnt[6] += cold_visits;
        }
        if is_batch_verify && unique_cold > 0 {
            self.live_cnt[1] += cold_visits;
            self.live_cnt[2] += unique_cold;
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
        dflash2_vram_bytes: u64,
        bi: usize,
        b: usize,
        is_prefill_step: bool,
        prefill_chunk_tokens: usize,
    ) {
        let wins = (prefill_chunk_tokens as u64).div_ceil(4096).max(1);
        let flags = (is_prefill_step, !is_prefill_step);
        self.record_delta_inner(delta, bytes, dflash2_vram_bytes, (bi, b), flags, wins);
    }

    fn record_delta_inner(
        &mut self,
        delta: &StepDelta,
        bytes: &PrecomputedStepBytes,
        dflash2_vram_bytes: u64,
        (bi, b): (usize, usize),
        (inc_prefill, inc_decode): (bool, bool),
        lbl_wins: u64,
    ) {
        let b_eff = b.max(1);
        let sh = |v| apportion_u64(v, bi, b_eff);
        let c = &delta.counters.cnt;
        let d = delta.residency_d;
        for (dst, v) in self.acc_ns.iter_mut().zip(delta.counters.ns) {
            *dst += v;
        }
        for (dst, &v) in self.acc_cnt[..5].iter_mut().zip(&c[..5]) {
            *dst += v;
        }
        self.acc_l0_waits.0 += delta.l0_d.event_waits;
        self.acc_l0_waits.1 += delta.l0_d.event_futex_fallbacks;
        for i in [0, 1, 8, 9] {
            self.acc_res[i] += d[i];
        }
        if inc_decode {
            self.acc_res[2] += d[2];
            self.acc_res[3] += d[3];
            self.acc_res[7] += sh(d[7]);
            self.acc_decode_routed_ext += sh(d[3]);
        }
        if inc_prefill {
            self.acc_res[4] += d[4];
            self.acc_res[5] += d[5];
            self.acc_res[6] += sh(d[6]);
        }
        self.acc_total_routed_ext += sh(d[1]);
        self.add_proc_hw(&delta.proc_hw, delta.ccs_d, delta.bcs_d, bi, b_eff);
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
            + c[10] * dflash2_vram_bytes;
        self.acc_hw.ddr5_read_bytes += sh(ddr5);
        self.acc_hw.vram_read_bytes += sh(vram);
        self.acc_cnt[9] += sh(c[9]);
        self.acc_cnt[12] += sh(c[12]);
    }

    pub(crate) fn account_prefill_untracked(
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
                self.live_cnt[9] += passes;
                self.live_cnt[11] += lbl_kv;
            }
            return;
        }
        if self.acc_cnt[12] < exp_emb {
            self.acc_hw.ddr5_read_bytes += exp_emb - self.acc_cnt[12];
            self.acc_cnt[12] = exp_emb;
        }
        if self.acc_cnt[9] == 0 && new_tokens > 0 {
            self.acc_cnt[9] += passes;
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
        r: &ExpertResidencyTracker,
        l0_end: L0Counters,
        ple: PleCacheStats,
        dflash2_vram_bytes: u64,
        prompt_new_tokens: usize,
        rls_slope_ms: f64,
    ) {
        let _ =
            self.flush_live_window(bytes, r, l0_end, ple, dflash2_vram_bytes, prompt_new_tokens);
        let res = self.acc_res;
        let c = self.acc_cnt;
        let ms = |i: usize| (self.acc_ns[i] as f64) * 1e-6;
        m.vram_hit_rate = ratio_or(res[0], res[1], -1.0);
        m.decode_vram_hit_rate = ratio_or(res[2], res[3], -1.0);
        m.prefill_vram_hit_rate = ratio_or(res[4], res[5], -1.0);
        m.prefill_promotions = res[6];
        m.decode_promotions = res[7];
        m.adaptive_k_rls_slope_ms = rls_slope_ms;
        m.route_wait_ms = ms(0);
        m.cpu_cold_ms = ms(1);
        m.lm_head_ms = ms(2);
        m.commit_ms = ms(3);
        m.host_ram_gb_s = if m.cpu_cold_ms > 0.0 && c[0] > 0 {
            (c[0] as f64) / (m.cpu_cold_ms * 1_000_000.0)
        } else {
            0.0
        };
        m.submit_gap_ms = compute_submit_gap_ms(
            m.decode_ms,
            m.route_wait_ms,
            m.cpu_cold_ms,
            m.draft_ms,
            m.lm_head_ms,
            m.commit_ms,
        );
        let dec_toks = m.generated.len().saturating_sub(1);
        if self.acc_decode_routed_ext > 0 && dec_toks > 0 && bytes.n_layers > 0 {
            m.mean_active_experts =
                (self.acc_decode_routed_ext as f64) / ((dec_toks * bytes.n_layers) as f64);
        } else if self.acc_total_routed_ext > 0 && bytes.n_layers > 0 {
            let tot_toks = (prompt_new_tokens + m.generated.len()).max(1);
            m.mean_active_experts =
                (self.acc_total_routed_ext as f64) / ((tot_toks * bytes.n_layers) as f64);
        }

        let mut hw = self.acc_hw;
        hw.gpu_ccs_busy_ratio = unit_ratio(self.acc_ccs.0, self.acc_ccs.1);
        hw.gpu_bcs_busy_ratio = unit_ratio(self.acc_bcs.0, self.acc_bcs.1);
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
            let p95 = (n * 95).div_ceil(100).saturating_sub(1).min(n - 1);
            hw.itl_p95_ms = f64::from(self.step_latencies_ms[p95]);
            hw.max_stall_ms = f64::from(self.step_latencies_ms[n - 1]);
        }
        m.hw = hw;
    }
}
