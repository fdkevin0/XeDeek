//! Internal atomic state container for [`crate::telemetry::metrics::ServerMetrics`].

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use crate::telemetry::histogram::AtomicHistogram;
use crate::telemetry::host_probe::{HostProber, HostTelemetry, TelemetryProbePaths};
use crate::telemetry::metrics_types::{
    compute_submit_gap_ms, CompletedRequestRecord, DaemonLifecycleSnapshot, ModelRuntimeInfo,
    RuntimeStatus,
};

pub(crate) const MAX_RECENT_REQUESTS: usize = 50;

/// TTFT Prometheus histogram buckets (seconds).
pub(crate) const TTFT_BUCKETS: [f64; 12] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];
/// TPOT Prometheus histogram buckets (seconds), refined across 13–33 tok/s (30–75 ms/tok).
pub(crate) const TPOT_BUCKETS: [f64; 15] = [
    0.005, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.075, 0.1, 0.25, 0.5,
];
/// Inter-batch token emission latency Prometheus histogram buckets (seconds).
pub(crate) const ITL_BUCKETS: [f64; 12] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0,
];
/// Phase duration Prometheus histogram buckets (seconds), extended up to 300s for long contexts.
pub(crate) const PHASE_BUCKETS: [f64; 13] = [
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];
/// Prompt length Prometheus histogram buckets (tokens).
pub(crate) const PROMPT_TOKEN_BUCKETS: [f64; 13] = [
    64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0, 65536.0, 131072.0,
    262144.0,
];
/// Generation length Prometheus histogram buckets (tokens).
pub(crate) const GEN_TOKEN_BUCKETS: [f64; 12] = [
    16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0,
];

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Debug, Default)]
struct AtomicF64(AtomicU64);

impl AtomicF64 {
    const fn new(val: f64) -> Self {
        Self(AtomicU64::new(val.to_bits()))
    }

    fn load(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    fn store(&self, val: f64) {
        self.0.store(val.to_bits(), Ordering::Relaxed);
    }

    fn store_if_pos(&self, val: f64) {
        if val.is_finite() && val > 0.0 {
            self.store(val);
        }
    }

    fn store_clamped_non_neg(&self, val: f64, hi: f64) {
        if val.is_finite() && val >= 0.0 {
            self.store(val.clamp(0.0, hi));
        }
    }
}

macro_rules! atomic_u64_group {
    ($atom:ident, $snap:ident { $($f:ident),* $(,)? }) => {
        #[derive(Default)]
        struct $atom { $($f: AtomicU64,)* }
        pub(crate) struct $snap { $(pub(crate) $f: u64,)* }
        impl $atom {
            fn reset(&self) { $(self.$f.store(0, Ordering::Relaxed);)* }
            fn snapshot(&self) -> $snap { $snap { $($f: self.$f.load(Ordering::Relaxed),)* } }
        }
    };
}

macro_rules! atomic_f64_group {
    ($atom:ident, $snap:ident { $($f:ident = $init:expr),* $(,)? }) => {
        struct $atom { $($f: AtomicF64,)* }
        pub(crate) struct $snap { $(pub(crate) $f: f64,)* }
        impl $atom {
            const fn new() -> Self { Self { $($f: AtomicF64::new($init),)* } }
            fn reset(&self) { $(self.$f.store($init);)* }
            fn snapshot(&self) -> $snap { $snap { $($f: self.$f.load(),)* } }
        }
    };
}

atomic_u64_group! { SessionCounters, SessionCountersSnap {
    req_stop, req_tool_calls, req_length, req_disconnect, req_error,
    prompt_tokens_total, cached_tokens_total, generated_tokens_total,
    spec_proposed_tokens_total, spec_accepted_tokens_total, spec_verify_rounds_total,
    verify_route_wait_us_total, verify_cpu_cold_us_total, draft_us_total,
    lm_head_us_total, commit_us_total, submit_gap_us_total,
    prefix_tier_l1, prefix_tier_l2, prefix_tier_l3, prefix_tier_miss,
    eplb_promotions_total, prefill_promotions_total, decode_promotions_total,
    l3_hits, l3_entries, l3_disk_bytes,
    nvme_read_bytes_total, nvme_write_bytes_total, majflt_total, ddr5_read_bytes_total,
    pcie_h2d_bytes_total, pcie_d2h_bytes_total, vram_read_bytes_total, gpu_joules_uj_total,
    cpu_utime_us_total, cpu_stime_us_total, cpu_nivcsw_total,
}}

atomic_f64_group! { LastGauges, LastGaugesSnap {
    ttft_ms = 0.0, decode_tok_s = 0.0, accept_rate = 0.0,
    vram_hit_rate = -1.0, decode_vram_hit_rate = -1.0, prefill_vram_hit_rate = -1.0,
    avg_k = 0.0, tokens_per_step = 0.0, eplb_swaps_per_round = 0.0,
    adaptive_k_rls_slope_ms = 0.0, l3_prefetch_recall = -1.0,
    cpu_dominated_layers_pct = -1.0, itl_p95_ms = 0.0, max_stall_ms = 0.0,
    batch_cold_dedup_ratio = 0.0, eplb_hits_before_eviction = -1.0,
    spin_wait_fallback_rate = -1.0, host_ram_gb_s = 0.0,
}}

macro_rules! define_histograms {
    ($($f:ident : $n:literal = $buckets:ident),* $(,)?) => {
        #[derive(Clone)]
        pub(crate) struct MetricsHistograms {
            $(pub(crate) $f: Arc<AtomicHistogram<$n>>,)*
        }
        impl MetricsHistograms {
            fn new() -> Self {
                Self { $($f: Arc::new(AtomicHistogram::new($buckets)),)* }
            }
            fn reset(&self) {
                $(self.$f.reset();)*
            }
        }
    };
}

define_histograms! {
    ttft_s: 12 = TTFT_BUCKETS,
    tpot_s: 15 = TPOT_BUCKETS,
    itl_s: 12 = ITL_BUCKETS,
    duration_s: 13 = PHASE_BUCKETS,
    queue_s: 13 = PHASE_BUCKETS,
    prefill_s: 13 = PHASE_BUCKETS,
    decode_s: 13 = PHASE_BUCKETS,
    prompt_tokens: 13 = PROMPT_TOKEN_BUCKETS,
    generation_tokens: 12 = GEN_TOKEN_BUCKETS,
}

#[derive(Default)]
pub(crate) struct ActiveSummary {
    pub(crate) requests: i64,
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) gen_tokens: u64,
    pub(crate) elapsed_s: f64,
    pub(crate) live_tok_s: f64,
}

/// Shared atomic counter/gauge snapshot captured once for both Prometheus `/metrics`
/// and `/api/metrics` dashboard JSON.
pub(crate) struct MetricsCoreSnapshot {
    pub(crate) host: HostTelemetry,
    pub(crate) info: ModelRuntimeInfo,
    pub(crate) daemon: DaemonLifecycleSnapshot,
    pub(crate) active: ActiveSummary,
    pub(crate) queued_requests: i64,
    pub(crate) http_rejections: [u64; 3],
    pub(crate) spec_draft_k: [u64; 8],
    pub(crate) accept_len_hist: [u64; 9],
    pub(crate) kv_cache_usage_ratio: f64,
    pub(crate) session_log_dropped: u64,
    pub(crate) prewarm_complete: bool,
    pub(crate) c: SessionCountersSnap,
    pub(crate) g: LastGaugesSnap,
}

pub(crate) struct DashboardSnapshot {
    pub(crate) core: MetricsCoreSnapshot,
    pub(crate) uptime_s: f64,
    pub(crate) recent: Vec<CompletedRequestRecord>,
    pub(crate) ttft_ms_q: [f64; 3],
    pub(crate) tpot_ms_q: [f64; 3],
    pub(crate) itl_ms_q: [f64; 3],
    pub(crate) duration_s_q: [f64; 3],
    pub(crate) queue_ms_q: [f64; 3],
}

#[derive(Debug, Clone, Default)]
struct ActiveRequestState {
    prompt_tokens: u64,
    cached_tokens: u64,
    gen_tokens: u64,
    start_ns: i64,
    first_tok_ns: i64,
    last_tok_ns: i64,
    first_batch_tokens: u64,
    elapsed_override_s: f64,
    live_tok_s: f64,
}

#[derive(Default)]
struct KvCacheMetrics(AtomicU64);

impl KvCacheMetrics {
    fn set_capacity(&self, cap: u64) {
        self.0.store(cap, Ordering::Relaxed);
    }

    fn reset(&self) {
        self.0.store(0, Ordering::Relaxed);
    }

    fn usage_ratio(&self, active_kv_tokens: u64, fallback_max_ctx: i32) -> f64 {
        let cap = self.0.load(Ordering::Relaxed);
        let eff = if cap > 0 {
            cap
        } else {
            u64::try_from(fallback_max_ctx).unwrap_or(0)
        };
        if eff > 0 {
            ((active_kv_tokens as f64) / (eff as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

pub(crate) struct MetricsState {
    epoch: Instant,
    mu: Mutex<(ModelRuntimeInfo, VecDeque<CompletedRequestRecord>)>,
    daemon: Mutex<DaemonLifecycleSnapshot>,
    active: Mutex<HashMap<String, ActiveRequestState>>,
    prober: HostProber,
    status_provider: Box<dyn Fn() -> RuntimeStatus + Send + Sync>,
    prewarm_probe_override: Mutex<Option<Arc<dyn Fn() -> bool + Send + Sync>>>,
    active_requests: AtomicI64,
    queued_requests: AtomicI64,
    kv_cache: KvCacheMetrics,
    http_rejections: [AtomicU64; 3],
    counters: SessionCounters,
    spec_draft_k_total: [AtomicU64; 9],
    accept_len_hist_total: [AtomicU64; 9],
    gauges: LastGauges,
    hist: MetricsHistograms,
}

impl std::fmt::Debug for MetricsState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetricsState").finish_non_exhaustive()
    }
}

impl MetricsState {
    pub(crate) fn new(
        info: ModelRuntimeInfo,
        probe_paths: TelemetryProbePaths,
        status_provider: Box<dyn Fn() -> RuntimeStatus + Send + Sync>,
    ) -> Self {
        Self {
            epoch: Instant::now(),
            mu: Mutex::new((info, VecDeque::new())),
            daemon: Mutex::default(),
            active: Mutex::default(),
            prober: HostProber::new(probe_paths),
            status_provider,
            prewarm_probe_override: Mutex::default(),
            active_requests: AtomicI64::default(),
            queued_requests: AtomicI64::default(),
            kv_cache: KvCacheMetrics::default(),
            http_rejections: Default::default(),
            counters: SessionCounters::default(),
            spec_draft_k_total: Default::default(),
            accept_len_hist_total: Default::default(),
            gauges: LastGauges::new(),
            hist: MetricsHistograms::new(),
        }
    }

    pub(crate) fn histograms(&self) -> MetricsHistograms {
        self.hist.clone()
    }

    pub(crate) fn set_kv_cache_capacity_tokens(&self, capacity_tokens: u64) {
        self.kv_cache.set_capacity(capacity_tokens);
    }

    pub(crate) fn set_runtime_info(&self, info: ModelRuntimeInfo) {
        let model_changed = {
            let mut guard = lock(&self.mu);
            let changed = !info.model_name.is_empty()
                && !guard.0.model_name.is_empty()
                && guard.0.model_name != info.model_name;
            guard.0 = info;
            if changed {
                guard.1.clear();
            }
            changed
        };
        if model_changed {
            self.reset_session_atomics();
        }
    }

    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        lock(&self.mu).0.clone()
    }

    pub(crate) fn set_probe_paths(&self, paths: TelemetryProbePaths) {
        self.prober.set_paths(paths);
    }

    pub(crate) fn probe_paths(&self) -> TelemetryProbePaths {
        self.prober.paths()
    }

    pub(crate) fn set_daemon_lifecycle(&self, snapshot: DaemonLifecycleSnapshot) {
        *lock(&self.daemon) = snapshot;
    }

    pub(crate) fn daemon_lifecycle(&self) -> DaemonLifecycleSnapshot {
        lock(&self.daemon).clone()
    }

    pub(crate) fn on_session_started(
        &self,
        info: ModelRuntimeInfo,
        runner_pid: Option<u32>,
        prewarm_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    ) {
        // Atomically bind the new model metadata and clear prior session history before
        // zeroing session-scoped counters/histograms so concurrent scrapes never mix models.
        {
            let mut guard = lock(&self.mu);
            guard.0 = info;
            guard.1.clear();
        }
        self.reset_session_atomics();
        self.prober.set_paths(
            runner_pid.map_or_else(TelemetryProbePaths::default, TelemetryProbePaths::for_pid),
        );
        *lock(&self.prewarm_probe_override) = prewarm_probe;
    }

    pub(crate) fn on_session_stopped(&self) {
        self.set_runtime_info(ModelRuntimeInfo {
            model_name: String::new(),
            ..ModelRuntimeInfo::default()
        });
        self.clear_active();
        self.kv_cache.reset();
        self.gauges.reset();
        *lock(&self.prewarm_probe_override) = None;
        self.prober.set_paths(TelemetryProbePaths::host_only());
    }

    fn clear_active(&self) {
        lock(&self.active).clear();
        self.active_requests.store(0, Ordering::Relaxed);
    }

    /// Resets all per-session histograms, request/token/spec/hardware counters, active table,
    /// and `last_*` gauges while preserving daemon-level uptime and HTTP rejection totals.
    fn reset_session_atomics(&self) {
        self.clear_active();
        self.kv_cache.reset();
        self.counters.reset();
        for slot in self
            .spec_draft_k_total
            .iter()
            .chain(&self.accept_len_hist_total)
        {
            slot.store(0, Ordering::Relaxed);
        }
        self.gauges.reset();
        self.hist.reset();
    }

    fn runtime_status(&self) -> RuntimeStatus {
        let mut status = (self.status_provider)();
        if let Some(probe) = lock(&self.prewarm_probe_override).clone() {
            status.prewarm_complete = probe();
        }
        status
    }

    pub(crate) fn prewarm_complete(&self) -> bool {
        self.runtime_status().prewarm_complete
    }

    fn now_ns(&self) -> i64 {
        (self.epoch.elapsed().as_nanos() as i64).max(1)
    }

    pub(crate) fn begin_request_with_id(
        &self,
        request_id: &str,
        prompt_tokens: usize,
        cached_tokens: i32,
    ) {
        self.begin_request_with_id_at_ns(request_id, prompt_tokens, cached_tokens, self.now_ns());
    }

    pub(crate) fn begin_request_with_id_at_ns(
        &self,
        request_id: &str,
        prompt_tokens: usize,
        cached_tokens: i32,
        now_ns: i64,
    ) {
        let mut active = lock(&self.active);
        active.insert(
            request_id.to_owned(),
            ActiveRequestState {
                prompt_tokens: prompt_tokens as u64,
                cached_tokens: cached_tokens.max(0) as u64,
                start_ns: now_ns.max(1),
                elapsed_override_s: -1.0,
                ..ActiveRequestState::default()
            },
        );
        self.active_requests
            .store(active.len() as i64, Ordering::Relaxed);
    }

    pub(crate) fn set_active_cached_tokens_for(&self, request_id: &str, cached_tokens: i32) {
        if let Some(entry) = lock(&self.active).get_mut(request_id) {
            entry.cached_tokens = cached_tokens.max(0) as u64;
        }
    }

    pub(crate) fn cancel_request(&self, request_id: &str) {
        let mut active = lock(&self.active);
        active.remove(request_id);
        self.active_requests
            .store(active.len() as i64, Ordering::Relaxed);
    }

    pub(crate) fn inc_queued_requests(&self) -> i64 {
        self.queued_requests.fetch_add(1, Ordering::AcqRel)
    }

    pub(crate) fn dec_queued_requests(&self) {
        let _ = self
            .queued_requests
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |c| {
                (c > 0).then_some(c - 1)
            });
    }

    pub(crate) fn queued_requests(&self) -> i64 {
        self.queued_requests.load(Ordering::Relaxed)
    }

    pub(crate) fn record_http_rejection(&self, status_code: u16) {
        let idx = match status_code {
            400 => 0,
            429 => 1,
            503 => 2,
            _ => return,
        };
        self.http_rejections[idx].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_prefix_cache_tier(&self, tier: i32) {
        let slot = match tier {
            0 => &self.counters.prefix_tier_miss,
            1 => &self.counters.prefix_tier_l1,
            2 => &self.counters.prefix_tier_l2,
            3 => &self.counters.prefix_tier_l3,
            _ => return,
        };
        slot.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn update_l3_cache_stats(&self, hits: u64, entries: u64, disk_bytes: u64) {
        self.counters.l3_hits.store(hits, Ordering::Relaxed);
        self.counters.l3_entries.store(entries, Ordering::Relaxed);
        self.counters
            .l3_disk_bytes
            .store(disk_bytes, Ordering::Relaxed);
    }

    pub(crate) fn on_active_tokens_for(
        &self,
        request_id: &str,
        delta_tokens: usize,
        elapsed_s_override: Option<f64>,
    ) {
        self.on_active_tokens_for_at_ns(
            request_id,
            delta_tokens,
            elapsed_s_override,
            self.now_ns(),
        );
    }

    pub(crate) fn on_active_tokens_for_at_ns(
        &self,
        request_id: &str,
        delta_tokens: usize,
        elapsed_s_override: Option<f64>,
        now_ns: i64,
    ) {
        if delta_tokens == 0 {
            return;
        }
        let now_ns = now_ns.max(1);
        let mut itl_sample_s = None;
        {
            let mut active = lock(&self.active);
            let Some(entry) = active.get_mut(request_id) else {
                return;
            };
            let prev = entry.gen_tokens;
            let total = prev + (delta_tokens as u64);
            entry.gen_tokens = total;

            if let Some(ov) = elapsed_s_override.filter(|&v| v > 0.0) {
                entry.elapsed_override_s = ov;
                entry.live_tok_s = (total as f64) / ov;
                return;
            }
            if prev == 0 {
                entry.first_tok_ns = now_ns;
                entry.last_tok_ns = now_ns;
                entry.first_batch_tokens = total;
                if total > 1 {
                    entry.live_tok_s =
                        (total as f64) / ((now_ns - entry.start_ns) as f64 * 1e-9).max(1e-6);
                }
                return;
            }

            let prev_tok_ns = entry.last_tok_ns;
            entry.last_tok_ns = now_ns;
            if prev_tok_ns > 0 && now_ns > prev_tok_ns {
                itl_sample_s = Some((now_ns - prev_tok_ns) as f64 * 1e-9);
            }
            let decode_s = if entry.first_tok_ns > 0 && now_ns > entry.first_tok_ns {
                (now_ns - entry.first_tok_ns) as f64 * 1e-9
            } else {
                0.0
            };
            entry.live_tok_s = if decode_s > 1e-6 && total > entry.first_batch_tokens {
                ((total - entry.first_batch_tokens) as f64) / decode_s
            } else {
                (total as f64) / ((now_ns - entry.start_ns) as f64 * 1e-9).max(1e-6)
            };
        }
        if let Some(itl_s) = itl_sample_s {
            self.hist.itl_s.observe(itl_s);
        }
    }

    pub(crate) fn end_request_with_id(&self, request_id: &str, mut rec: CompletedRequestRecord) {
        self.cancel_request(request_id);

        let (c, hw) = (&self.counters, &rec.hw);
        let finish_counter = match rec.finish_reason.as_str() {
            "stop" => &c.req_stop,
            "tool_calls" => &c.req_tool_calls,
            "length" => &c.req_length,
            "disconnect" | "shutdown" => &c.req_disconnect,
            _ => &c.req_error,
        };
        finish_counter.fetch_add(1, Ordering::Relaxed);

        if !(rec.submit_gap_ms.is_finite() && rec.submit_gap_ms > 0.0) {
            rec.submit_gap_ms = compute_submit_gap_ms(
                rec.decode_ms,
                rec.route_wait_ms,
                rec.cpu_cold_ms,
                rec.draft_ms,
                rec.lm_head_ms,
                rec.commit_ms,
            );
        }

        for (dst, val) in [
            (&c.prompt_tokens_total, rec.prompt_tokens as u64),
            (&c.cached_tokens_total, rec.cached_tokens.max(0) as u64),
            (&c.generated_tokens_total, rec.gen_tokens as u64),
            (&c.spec_proposed_tokens_total, rec.spec_proposed_tokens),
            (&c.spec_accepted_tokens_total, rec.spec_accepted_tokens),
            (&c.spec_verify_rounds_total, rec.spec_verify_rounds),
            (
                &c.eplb_promotions_total,
                rec.prefill_promotions + rec.decode_promotions,
            ),
            (&c.prefill_promotions_total, rec.prefill_promotions),
            (&c.decode_promotions_total, rec.decode_promotions),
            (&c.nvme_read_bytes_total, hw.nvme_read_bytes),
            (&c.nvme_write_bytes_total, hw.nvme_write_bytes),
            (&c.majflt_total, hw.majflt),
            (&c.ddr5_read_bytes_total, hw.ddr5_read_bytes),
            (&c.pcie_h2d_bytes_total, hw.pcie_h2d_bytes),
            (&c.pcie_d2h_bytes_total, hw.pcie_d2h_bytes),
            (&c.vram_read_bytes_total, hw.vram_read_bytes),
            (&c.cpu_nivcsw_total, hw.cpu_nivcsw),
        ] {
            if val > 0 {
                dst.fetch_add(val, Ordering::Relaxed);
            }
        }
        for (dst, val, scale) in [
            (&c.verify_route_wait_us_total, rec.route_wait_ms, 1e3),
            (&c.verify_cpu_cold_us_total, rec.cpu_cold_ms, 1e3),
            (&c.draft_us_total, rec.draft_ms, 1e3),
            (&c.lm_head_us_total, rec.lm_head_ms, 1e3),
            (&c.commit_us_total, rec.commit_ms, 1e3),
            (&c.submit_gap_us_total, rec.submit_gap_ms, 1e3),
            (&c.cpu_utime_us_total, hw.cpu_utime_ms, 1e3),
            (&c.cpu_stime_us_total, hw.cpu_stime_ms, 1e3),
            (&c.gpu_joules_uj_total, hw.gpu_joules, 1e6),
        ] {
            if val.is_finite() && val > 0.0 {
                let scaled = (val * scale).min(1e15).round() as u64;
                if scaled > 0 {
                    dst.fetch_add(scaled, Ordering::Relaxed);
                }
            }
        }
        if rec.spec_verify_rounds > 0 {
            self.gauges
                .eplb_swaps_per_round
                .store((rec.decode_promotions as f64) / (rec.spec_verify_rounds as f64));
        }
        add_hist_array(&self.spec_draft_k_total, &rec.k_hist);
        add_hist_array(&self.accept_len_hist_total, &rec.hw.accept_len_hist);
        if rec.cache_tier >= 0 {
            self.record_prefix_cache_tier(rec.cache_tier);
        }

        self.observe_latencies(&rec);

        let mut guard = lock(&self.mu);
        guard.1.push_back(rec);
        while guard.1.len() > MAX_RECENT_REQUESTS {
            guard.1.pop_front();
        }
    }

    pub(crate) fn active_requests(&self) -> i64 {
        self.active_requests.load(Ordering::Relaxed)
    }

    pub(crate) fn active_live_tok_s(&self) -> f64 {
        lock(&self.active).values().map(|e| e.live_tok_s).sum()
    }

    pub(crate) fn sample_host_telemetry(&self, force_refresh: bool) -> HostTelemetry {
        self.prober.sample(force_refresh)
    }

    pub(crate) fn active_elapsed_s(&self) -> f64 {
        self.active_summary().elapsed_s
    }

    fn active_summary(&self) -> ActiveSummary {
        let now_ns = self.now_ns();
        let active = lock(&self.active);
        let mut s = ActiveSummary {
            requests: active.len() as i64,
            ..ActiveSummary::default()
        };
        for e in active.values() {
            s.prompt_tokens = s.prompt_tokens.saturating_add(e.prompt_tokens);
            s.cached_tokens = s.cached_tokens.saturating_add(e.cached_tokens);
            s.gen_tokens = s.gen_tokens.saturating_add(e.gen_tokens);
            let e_elapsed = if e.elapsed_override_s >= 0.0 {
                e.elapsed_override_s
            } else if e.start_ns > 0 && now_ns > e.start_ns {
                (now_ns - e.start_ns) as f64 * 1e-9
            } else {
                0.0
            };
            s.elapsed_s = s.elapsed_s.max(e_elapsed);
            s.live_tok_s += e.live_tok_s;
        }
        s
    }

    fn capture_core_snapshot(&self, info: ModelRuntimeInfo) -> MetricsCoreSnapshot {
        let host = self.prober.sample(false);
        let status = self.runtime_status();
        let daemon = self.daemon_lifecycle();
        let active = self.active_summary();
        let active_kv = active.prompt_tokens.saturating_add(active.gen_tokens);
        let kv_cache_usage_ratio = self.kv_cache.usage_ratio(active_kv, info.max_ctx);
        MetricsCoreSnapshot {
            host,
            info,
            daemon,
            active,
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            http_rejections: load_array(&self.http_rejections),
            spec_draft_k: load_array(&self.spec_draft_k_total[1..]),
            accept_len_hist: load_array(&self.accept_len_hist_total),
            kv_cache_usage_ratio,
            session_log_dropped: status.session_log_dropped,
            prewarm_complete: status.prewarm_complete,
            c: self.counters.snapshot(),
            g: self.gauges.snapshot(),
        }
    }

    pub(crate) fn prometheus_snapshot(&self) -> MetricsCoreSnapshot {
        self.capture_core_snapshot(self.runtime_info())
    }

    pub(crate) fn dashboard_snapshot(&self) -> DashboardSnapshot {
        let uptime_s = self.epoch.elapsed().as_secs_f64();
        let (info, recent) = {
            let g = lock(&self.mu);
            (g.0.clone(), g.1.iter().cloned().collect())
        };
        let core = self.capture_core_snapshot(info);
        let qs = [0.50, 0.95, 0.99];
        DashboardSnapshot {
            core,
            uptime_s,
            recent,
            ttft_ms_q: qs.map(|q| self.hist.ttft_s.quantile_ms(q)),
            tpot_ms_q: qs.map(|q| self.hist.tpot_s.quantile_ms(q)),
            itl_ms_q: qs.map(|q| self.hist.itl_s.quantile_ms(q)),
            duration_s_q: qs.map(|q| self.hist.duration_s.quantile(q)),
            queue_ms_q: qs.map(|q| self.hist.queue_s.quantile_ms(q)),
        }
    }

    fn observe_latencies(&self, rec: &CompletedRequestRecord) {
        let (g, hw) = (&self.gauges, &rec.hw);
        if rec.ttft_ms > 0.0 {
            g.ttft_ms.store(rec.ttft_ms);
            self.hist.ttft_s.observe(rec.ttft_ms * 1e-3);
        }
        if rec.decode_tok_s > 0.0 {
            g.decode_tok_s.store(rec.decode_tok_s);
        }
        if rec.finish_reason != "error" {
            g.accept_rate.store(rec.accept_rate.clamp(0.0, 1.0));
        }
        for (dst, val, hi) in [
            (&g.vram_hit_rate, rec.vram_hit_rate, 1.0),
            (&g.decode_vram_hit_rate, rec.decode_vram_hit_rate, 1.0),
            (&g.prefill_vram_hit_rate, rec.prefill_vram_hit_rate, 1.0),
            (&g.l3_prefetch_recall, rec.l3_prefetch_recall, 1.0),
            (
                &g.cpu_dominated_layers_pct,
                hw.cpu_dominated_layers_pct,
                100.0,
            ),
            (&g.spin_wait_fallback_rate, hw.spin_wait_fallback_rate, 1.0),
        ] {
            dst.store_clamped_non_neg(val, hi);
        }
        for (dst, val) in [
            (&g.avg_k, rec.avg_k),
            (&g.tokens_per_step, rec.tokens_per_step),
            (&g.adaptive_k_rls_slope_ms, rec.adaptive_k_rls_slope_ms),
            (&g.host_ram_gb_s, rec.host_ram_gb_s),
            (&g.itl_p95_ms, hw.itl_p95_ms),
            (&g.max_stall_ms, hw.max_stall_ms),
            (&g.batch_cold_dedup_ratio, hw.batch_cold_dedup_ratio),
        ] {
            dst.store_if_pos(val);
        }
        if hw.eplb_hits_before_eviction.is_finite() && hw.eplb_hits_before_eviction >= 0.0 {
            g.eplb_hits_before_eviction
                .store(hw.eplb_hits_before_eviction);
        }

        let tpot_s = if rec.tpot_ms > 0.0 {
            rec.tpot_ms * 1e-3
        } else if rec.gen_tokens > 1 && rec.decode_ms > 0.0 {
            (rec.decode_ms / ((rec.gen_tokens - 1) as f64)) * 1e-3
        } else if rec.gen_tokens > 1 && rec.decode_tok_s > 0.0 {
            1.0 / rec.decode_tok_s
        } else {
            0.0
        };
        if tpot_s > 0.0 {
            self.hist.tpot_s.observe(tpot_s);
        }
        if rec.queue_wait_ms >= 0.0 {
            self.hist.queue_s.observe(rec.queue_wait_ms * 1e-3);
        }
        for (h, val) in [
            (&self.hist.duration_s, rec.wall_s),
            (&self.hist.prefill_s, rec.prefill_ms * 1e-3),
            (&self.hist.decode_s, rec.decode_ms * 1e-3),
            (&self.hist.prompt_tokens, rec.prompt_tokens as f64),
        ] {
            if val > 0.0 {
                h.observe(val);
            }
        }
        if rec.gen_tokens > 0 {
            self.hist.generation_tokens.observe(rec.gen_tokens as f64);
        }
    }
}

fn load_array<const N: usize>(src: &[AtomicU64]) -> [u64; N] {
    std::array::from_fn(|i| src[i].load(Ordering::Relaxed))
}

fn add_hist_array<const N: usize>(dst: &[AtomicU64; N], src: &[u64; N]) {
    for (slot, &cnt) in dst.iter().zip(src) {
        if cnt > 0 {
            slot.fetch_add(cnt, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_requests_isolate_itl_and_live_tok_s() {
        let state = MetricsState::new(
            ModelRuntimeInfo::default(),
            TelemetryProbePaths::default(),
            Box::new(RuntimeStatus::default),
        );

        state.begin_request_with_id_at_ns("req-a", 128, 0, 1_000_000);
        state.begin_request_with_id_at_ns("req-b", 256, 64, 5_000_000);
        assert_eq!(state.active_requests(), 2);

        state.on_active_tokens_for_at_ns("req-a", 1, None, 10_000_000);
        state.on_active_tokens_for_at_ns("req-b", 1, None, 15_000_000);
        assert_eq!(state.hist.itl_s.count(), 0);

        state.on_active_tokens_for_at_ns("req-b", 1, None, 35_000_000);
        state.on_active_tokens_for_at_ns("req-a", 2, None, 60_000_000);
        assert_eq!(state.hist.itl_s.count(), 2);
        assert!((state.hist.itl_s.sum() - 0.070).abs() < 1e-9);
        assert!((state.active_live_tok_s() - 90.0).abs() < 1e-6);

        state.end_request_with_id("req-a", CompletedRequestRecord::default());
        assert_eq!(state.active_requests(), 1);
        assert!((state.active_live_tok_s() - 50.0).abs() < 1e-6);

        state.cancel_request("req-b");
        assert_eq!(state.active_requests(), 0);
        assert_eq!(state.active_live_tok_s(), 0.0);
    }
}
