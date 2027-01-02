//! Server runtime metrics store and atomic request-lifecycle tracking.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use tokio::time::Instant as TokioInstant;

use crate::telemetry::histogram::AtomicHistogram;
use crate::telemetry::host_probe::{HostProber, HostTelemetry, TelemetryProbePaths};
use crate::telemetry::metrics_types::{
    compute_submit_gap_ms, CompletedRequestRecord, DaemonLifecycleSnapshot, ModelRuntimeInfo,
    RuntimeStatus,
};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Debug, Default)]
pub(crate) struct AtomicCounter(AtomicU64);

impl AtomicCounter {
    #[inline]
    pub(crate) fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn set(&self, val: u64) {
        self.0.store(val, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn add(&self, val: u64) {
        if val > 0 {
            self.0.fetch_add(val, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct AtomicF64(AtomicU64);

impl AtomicF64 {
    const fn new(val: f64) -> Self {
        Self(AtomicU64::new(val.to_bits()))
    }

    #[inline]
    pub(crate) fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    #[inline]
    fn set(&self, val: f64) {
        self.0.store(val.to_bits(), Ordering::Relaxed);
    }

    fn set_if_pos(&self, val: f64) {
        if val.is_finite() && val > 0.0 {
            self.set(val);
        }
    }

    fn set_clamped_non_neg(&self, val: f64, hi: f64) {
        if val.is_finite() && val >= 0.0 {
            self.set(val.clamp(0.0, hi));
        }
    }
}

macro_rules! atomic_u64_group {
    ($name:ident { $($f:ident),* $(,)? }) => {
        #[derive(Default)]
        pub(crate) struct $name { $(pub(crate) $f: AtomicCounter,)* }
        impl $name {
            fn reset(&self) { $(self.$f.set(0);)* }
        }
    };
}

macro_rules! atomic_f64_group {
    ($name:ident { $($f:ident = $init:expr),* $(,)? }) => {
        pub(crate) struct $name { $(pub(crate) $f: AtomicF64,)* }
        impl $name {
            const fn new() -> Self { Self { $($f: AtomicF64::new($init),)* } }
            fn reset(&self) { $(self.$f.set($init);)* }
        }
    };
}

macro_rules! for_each_waterfall_stage {
    ($mac:ident) => {
        $mac! {
            (verify_route_wait_us_total, route_wait_ms, "verify_route_wait_seconds", "Cumulative router wait seconds."),
            (verify_cpu_cold_us_total, cpu_cold_ms, "verify_cpu_cold_seconds", "Cumulative CPU cold MoE seconds."),
            (draft_us_total, draft_ms, "draft_seconds", "Cumulative speculative draft seconds."),
            (lm_head_us_total, lm_head_ms, "lm_head_seconds", "Cumulative LM head & sampling seconds."),
            (commit_us_total, commit_ms, "commit_seconds", "Cumulative commit & snapshot seconds."),
            (submit_gap_us_total, submit_gap_ms, "submit_gap_seconds", "Cumulative residual decode bucket seconds (decode_ms - accounted_buckets; not pure CPU submit overhead)."),
        }
    };
}

macro_rules! for_each_hw_u64_counter {
    ($mac:ident) => {
        $mac! {
            (nvme_read_bytes_total, nvme_read_bytes, "nvme_read_bytes", "Cumulative per-request NVMe read bytes."),
            (nvme_write_bytes_total, nvme_write_bytes, "nvme_write_bytes", "Cumulative per-request NVMe write bytes."),
            (majflt_total, majflt, "majflt", "Cumulative per-request major page faults."),
            (ddr5_read_bytes_total, ddr5_read_bytes, "ddr5_read_bytes", "Cumulative DDR5 host RAM bytes read."),
            (pcie_h2d_bytes_total, pcie_h2d_bytes, "pcie_h2d_bytes", "Cumulative PCIe host-to-device DMA bytes."),
            (pcie_d2h_bytes_total, pcie_d2h_bytes, "pcie_d2h_bytes", "Cumulative PCIe device-to-host DMA bytes."),
            (vram_read_bytes_total, vram_read_bytes, "vram_read_bytes", "Cumulative estimated GDDR6 VRAM bytes read."),
            (cpu_nivcsw_total, cpu_nivcsw, "cpu_nivcsw", "Cumulative involuntary context switches across requests."),
        }
    };
}

pub(crate) use {for_each_hw_u64_counter, for_each_waterfall_stage};

atomic_u64_group! { SessionCounters {
    req_stop, req_tool_calls, req_length, req_disconnect, req_error,
    prompt_tokens_total, cached_tokens_total, generated_tokens_total,
    spec_proposed_tokens_total, spec_accepted_tokens_total, spec_verify_rounds_total,
    verify_route_wait_us_total, verify_cpu_cold_us_total, draft_us_total,
    lm_head_us_total, commit_us_total, submit_gap_us_total,
    prefix_tier_l1, prefix_tier_l2, prefix_tier_miss,
    vision_cache_hits, vision_cache_misses,
    eplb_promotions_total, prefill_promotions_total, decode_promotions_total,
    l2_hits, l2_entries, l2_disk_bytes,
    nvme_read_bytes_total, nvme_write_bytes_total, majflt_total, ddr5_read_bytes_total,
    pcie_h2d_bytes_total, pcie_d2h_bytes_total, vram_read_bytes_total, gpu_joules_uj_total,
    cpu_utime_us_total, cpu_stime_us_total, cpu_nivcsw_total,
}}

atomic_f64_group! { LastGauges {
    ttft_ms = 0.0, decode_tok_s = 0.0, accept_rate = 0.0,
    vram_hit_rate = -1.0, decode_vram_hit_rate = -1.0, prefill_vram_hit_rate = -1.0,
    avg_k = 0.0, tokens_per_step = 0.0, eplb_swaps_per_round = 0.0,
    adaptive_k_rls_slope_ms = 0.0, l3_prefetch_recall = -1.0,
    cpu_dominated_layers_pct = -1.0, itl_p95_ms = 0.0, max_stall_ms = 0.0,
    batch_cold_dedup_ratio = 0.0, eplb_hits_before_eviction = -1.0,
    spin_wait_fallback_rate = -1.0, host_ram_gb_s = 0.0,
}}

macro_rules! define_histograms {
    ($($f:ident : $n:literal = $buckets:expr),* $(,)?) => {
        pub(crate) struct MetricsHistograms {
            $(pub(crate) $f: AtomicHistogram<$n>,)*
        }
        impl MetricsHistograms {
            fn new() -> Self { Self { $($f: AtomicHistogram::new($buckets),)* } }
            fn reset(&self) { $(self.$f.reset();)* }
        }
    };
}

define_histograms! {
    ttft_s: 12 = ServerMetrics::TTFT_BUCKETS,
    tpot_s: 15 = ServerMetrics::TPOT_BUCKETS,
    itl_s: 12 = ServerMetrics::ITL_BUCKETS,
    duration_s: 13 = ServerMetrics::PHASE_BUCKETS,
    queue_s: 13 = ServerMetrics::PHASE_BUCKETS,
    prefill_s: 13 = ServerMetrics::PHASE_BUCKETS,
    decode_s: 13 = ServerMetrics::PHASE_BUCKETS,
    prompt_tokens: 13 = ServerMetrics::PROMPT_TOKEN_BUCKETS,
    generation_tokens: 12 = ServerMetrics::GEN_TOKEN_BUCKETS,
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

pub(crate) struct MetricsState {
    pub(crate) epoch: Instant,
    mu: Mutex<(ModelRuntimeInfo, VecDeque<CompletedRequestRecord>)>,
    daemon: Mutex<(DaemonLifecycleSnapshot, TokioInstant)>,
    active: Mutex<HashMap<String, ActiveRequestState>>,
    prober: HostProber,
    status_provider: Box<dyn Fn() -> RuntimeStatus + Send + Sync>,
    prewarm_probe_override: Mutex<Option<Arc<dyn Fn() -> bool + Send + Sync>>>,
    active_requests: AtomicI64,
    pub(crate) queued_requests: AtomicI64,
    kv_cache_capacity: AtomicU64,
    pub(crate) http_rejections: [AtomicCounter; 3],
    pub(crate) counters: SessionCounters,
    pub(crate) spec_draft_k_total: [AtomicCounter; 9],
    pub(crate) accept_len_hist_total: [AtomicCounter; 9],
    pub(crate) gauges: LastGauges,
    pub(crate) hist: MetricsHistograms,
}

impl std::fmt::Debug for MetricsState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetricsState").finish_non_exhaustive()
    }
}

impl MetricsState {
    fn clear_active(&self) {
        lock(&self.active).clear();
        self.active_requests.store(0, Ordering::Relaxed);
    }

    fn reset_session_atomics(&self) {
        self.clear_active();
        self.kv_cache_capacity.store(0, Ordering::Relaxed);
        self.counters.reset();
        for slot in self
            .spec_draft_k_total
            .iter()
            .chain(&self.accept_len_hist_total)
        {
            slot.set(0);
        }
        self.gauges.reset();
        self.hist.reset();
    }

    pub(crate) fn runtime_status(&self) -> RuntimeStatus {
        let mut status = (self.status_provider)();
        if let Some(probe) = lock(&self.prewarm_probe_override).clone() {
            status.prewarm_complete = probe();
        }
        status
    }

    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        lock(&self.mu).0.clone()
    }

    pub(crate) fn runtime_info_and_recent(
        &self,
    ) -> (ModelRuntimeInfo, Vec<CompletedRequestRecord>) {
        let g = lock(&self.mu);
        (g.0.clone(), g.1.iter().cloned().collect())
    }

    pub(crate) fn daemon_lifecycle(&self) -> DaemonLifecycleSnapshot {
        let (mut snapshot, published_at) = lock(&self.daemon).clone();
        if let Some(ttl) = &mut snapshot.keep_alive_remaining_s {
            *ttl = ttl.saturating_sub(published_at.elapsed().as_secs());
        }
        snapshot
    }

    pub(crate) fn sample_host(&self, force_refresh: bool) -> HostTelemetry {
        self.prober.sample(force_refresh)
    }

    fn now_ns(&self) -> i64 {
        (self.epoch.elapsed().as_nanos() as i64).max(1)
    }

    pub(crate) fn active_summary(&self) -> ActiveSummary {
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

    pub(crate) fn kv_cache_usage_ratio(&self, active: &ActiveSummary, max_ctx: i32) -> f64 {
        let cap = self.kv_cache_capacity.load(Ordering::Relaxed);
        let eff = if cap > 0 {
            cap
        } else {
            u64::try_from(max_ctx).unwrap_or(0)
        };
        if eff > 0 {
            ((active.prompt_tokens.saturating_add(active.gen_tokens) as f64) / (eff as f64))
                .clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Central observability store backing `/metrics` (Prometheus) and `/api/metrics` (JSON).
#[derive(Debug)]
pub struct ServerMetrics {
    pub(crate) state: Arc<MetricsState>,
    pub(crate) registry: OnceLock<prometheus_client::registry::Registry>,
}

impl ServerMetrics {
    /// Maximum recent completed requests kept for the dashboard table.
    pub const MAX_RECENT_REQUESTS: usize = 50;
    /// TTFT Prometheus histogram buckets (seconds).
    pub const TTFT_BUCKETS: [f64; 12] = [
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    ];
    /// TPOT Prometheus histogram buckets (seconds), refined across 13–33 tok/s (30–75 ms/tok).
    pub const TPOT_BUCKETS: [f64; 15] = [
        0.005, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.075, 0.1, 0.25,
        0.5,
    ];
    /// Inter-batch token emission latency Prometheus histogram buckets (seconds).
    pub const ITL_BUCKETS: [f64; 12] = [
        0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0,
    ];
    /// Phase duration Prometheus histogram buckets (seconds), extended up to 300s for long contexts.
    pub const PHASE_BUCKETS: [f64; 13] = [
        0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
    ];
    /// Prompt length Prometheus histogram buckets (tokens).
    pub const PROMPT_TOKEN_BUCKETS: [f64; 13] = [
        64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0, 65536.0,
        131072.0, 262144.0,
    ];
    /// Generation length Prometheus histogram buckets (tokens).
    pub const GEN_TOKEN_BUCKETS: [f64; 12] = [
        16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0,
    ];

    /// Creates a new [`ServerMetrics`] with initial runtime metadata and host probe paths.
    #[must_use]
    pub fn new(info: ModelRuntimeInfo, probe_paths: TelemetryProbePaths) -> Self {
        Self::with_status_provider(info, probe_paths, RuntimeStatus::default)
    }

    /// Creates a new [`ServerMetrics`] with a live [`RuntimeStatus`] provider sampled on render.
    #[must_use]
    pub fn with_status_provider(
        info: ModelRuntimeInfo,
        probe_paths: TelemetryProbePaths,
        status_provider: impl Fn() -> RuntimeStatus + Send + Sync + 'static,
    ) -> Self {
        let state = Arc::new(MetricsState {
            epoch: Instant::now(),
            mu: Mutex::new((info, VecDeque::new())),
            daemon: Mutex::new((DaemonLifecycleSnapshot::default(), TokioInstant::now())),
            active: Mutex::default(),
            prober: HostProber::new(probe_paths),
            status_provider: Box::new(status_provider),
            prewarm_probe_override: Mutex::default(),
            active_requests: AtomicI64::default(),
            queued_requests: AtomicI64::default(),
            kv_cache_capacity: AtomicU64::default(),
            http_rejections: Default::default(),
            counters: SessionCounters::default(),
            spec_draft_k_total: Default::default(),
            accept_len_hist_total: Default::default(),
            gauges: LastGauges::new(),
            hist: MetricsHistograms::new(),
        });
        Self {
            state,
            registry: OnceLock::new(),
        }
    }

    /// Updates the runtime metadata snapshot.
    pub fn set_runtime_info(&self, info: ModelRuntimeInfo) {
        let model_changed = {
            let mut guard = lock(&self.state.mu);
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
            self.state.reset_session_atomics();
        }
    }

    /// Returns a clone of the current [`ModelRuntimeInfo`].
    #[must_use]
    pub fn runtime_info(&self) -> ModelRuntimeInfo {
        self.state.runtime_info()
    }

    /// Replaces the probed host filesystem paths (useful for unit tests).
    pub fn set_probe_paths(&self, paths: TelemetryProbePaths) {
        self.state.prober.set_paths(paths);
    }

    /// Returns a clone of the currently configured [`TelemetryProbePaths`].
    #[must_use]
    pub fn probe_paths(&self) -> TelemetryProbePaths {
        self.state.prober.paths()
    }

    /// Updates the daemon lifecycle snapshot exposed via `/api/metrics` and `/metrics`.
    pub fn set_daemon_lifecycle(&self, snapshot: DaemonLifecycleSnapshot) {
        *lock(&self.state.daemon) = (snapshot, TokioInstant::now());
    }

    /// Returns a clone of the current [`DaemonLifecycleSnapshot`].
    #[must_use]
    pub fn daemon_lifecycle(&self) -> DaemonLifecycleSnapshot {
        self.state.daemon_lifecycle()
    }

    /// Binds telemetry to a newly started model session, resetting session-scoped metrics and
    /// switching `/proc` probes to `runner_pid` (or `/proc/self` when `None`).
    pub fn on_session_started(
        &self,
        info: ModelRuntimeInfo,
        runner_pid: Option<u32>,
        prewarm_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    ) {
        {
            let mut guard = lock(&self.state.mu);
            guard.0 = info;
            guard.1.clear();
        }
        self.state.reset_session_atomics();
        self.state.prober.set_paths(
            runner_pid.map_or_else(TelemetryProbePaths::default, TelemetryProbePaths::for_pid),
        );
        *lock(&self.state.prewarm_probe_override) = prewarm_probe;
    }

    /// Sets total KV cache token capacity for `xedeek_kv_cache_usage_ratio` (`0` falls back to `max_ctx`).
    pub fn set_kv_cache_capacity_tokens(&self, capacity_tokens: u64) {
        self.state
            .kv_cache_capacity
            .store(capacity_tokens, Ordering::Relaxed);
    }

    /// Detaches telemetry from a stopped model session, resetting gauges and switching to host-only probes.
    pub fn on_session_stopped(&self) {
        self.set_runtime_info(ModelRuntimeInfo {
            model_name: String::new(),
            ..ModelRuntimeInfo::default()
        });
        self.state.clear_active();
        self.state.kv_cache_capacity.store(0, Ordering::Relaxed);
        self.state.gauges.reset();
        *lock(&self.state.prewarm_probe_override) = None;
        self.state
            .prober
            .set_paths(TelemetryProbePaths::host_only());
    }

    /// Returns whether background mmap page-cache prewarming has completed.
    #[must_use]
    pub fn prewarm_complete(&self) -> bool {
        self.state.runtime_status().prewarm_complete
    }

    /// Marks the start of an active inference request tracked under `request_id`.
    pub fn begin_request_with_id(
        &self,
        request_id: &str,
        prompt_tokens: usize,
        cached_tokens: i32,
    ) {
        self.begin_request_at_ns(
            request_id,
            prompt_tokens,
            cached_tokens,
            self.state.now_ns(),
        );
    }

    fn begin_request_at_ns(
        &self,
        request_id: &str,
        prompt_tokens: usize,
        cached_tokens: i32,
        now_ns: i64,
    ) {
        let mut active = lock(&self.state.active);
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
        self.state
            .active_requests
            .store(active.len() as i64, Ordering::Relaxed);
    }

    /// Updates cached token count for the active request tracked under `request_id`.
    pub fn set_active_cached_tokens_for(&self, request_id: &str, cached_tokens: i32) {
        if let Some(entry) = lock(&self.state.active).get_mut(request_id) {
            entry.cached_tokens = cached_tokens.max(0) as u64;
        }
    }

    /// Removes an active request entry without recording completion metrics (e.g. abrupt drop).
    pub fn cancel_request(&self, request_id: &str) {
        let mut active = lock(&self.state.active);
        active.remove(request_id);
        self.state
            .active_requests
            .store(active.len() as i64, Ordering::Relaxed);
    }

    /// Increments the queued-request counter and returns the previous count.
    pub fn inc_queued_requests(&self) -> i64 {
        self.state.queued_requests.fetch_add(1, Ordering::AcqRel)
    }

    /// Saturating decrement of the queued-request counter.
    pub fn dec_queued_requests(&self) {
        let _ = self
            .state
            .queued_requests
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |c| {
                (c > 0).then_some(c - 1)
            });
    }

    /// Returns the number of queued requests waiting for GPU execution.
    #[must_use]
    pub fn queued_requests(&self) -> i64 {
        self.state.queued_requests.load(Ordering::Relaxed)
    }

    /// Records a pre-inference HTTP rejection (`400`, `429`, or `503`).
    pub fn record_http_rejection(&self, status_code: u16) {
        let idx = match status_code {
            400 => 0,
            429 => 1,
            503 => 2,
            _ => return,
        };
        self.state.http_rejections[idx].add(1);
    }

    /// Records a prefix-cache lookup tier outcome (`0`=miss, `1`=l1 VRAM, `2`=l2 NVMe).
    pub fn record_prefix_cache_tier(&self, tier: i32) {
        let slot = match tier {
            0 => &self.state.counters.prefix_tier_miss,
            1 => &self.state.counters.prefix_tier_l1,
            2 => &self.state.counters.prefix_tier_l2,
            _ => return,
        };
        slot.add(1);
    }

    /// Records a process-local vision embedding cache hit (CPU ViT skipped).
    pub fn record_vision_cache_hit(&self) {
        self.state.counters.vision_cache_hits.add(1);
    }

    /// Records a process-local vision embedding cache miss (CPU ViT invoked).
    pub fn record_vision_cache_miss(&self) {
        self.state.counters.vision_cache_misses.add(1);
    }

    /// Updates L2 NVMe persistent prefix-cache statistics.
    pub fn update_l2_cache_stats(&self, hits: u64, entries: u64, disk_bytes: u64) {
        self.state.counters.l2_hits.set(hits);
        self.state.counters.l2_entries.set(entries);
        self.state.counters.l2_disk_bytes.set(disk_bytes);
    }

    /// Records live token progress for the in-flight request tracked under `request_id`.
    pub fn on_active_tokens_for(
        &self,
        request_id: &str,
        delta_tokens: usize,
        elapsed_s_override: Option<f64>,
    ) {
        self.on_active_tokens_at_ns(
            request_id,
            delta_tokens,
            elapsed_s_override,
            self.state.now_ns(),
        );
    }

    fn on_active_tokens_at_ns(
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
            let mut active = lock(&self.state.active);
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
            self.state.hist.itl_s.observe(itl_s);
        }
    }

    /// Finalizes a completed request tracked under `request_id`.
    pub fn end_request_with_id(&self, request_id: &str, mut rec: CompletedRequestRecord) {
        self.cancel_request(request_id);

        let (c, hw) = (&self.state.counters, &rec.hw);
        match rec.finish_reason.as_str() {
            "stop" => &c.req_stop,
            "tool_calls" => &c.req_tool_calls,
            "length" => &c.req_length,
            "disconnect" | "shutdown" => &c.req_disconnect,
            _ => &c.req_error,
        }
        .add(1);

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
        ] {
            dst.add(val);
        }
        macro_rules! add_hw_u64 {
            ($(($counter:ident, $hw_field:ident, $_name:literal, $_help:literal),)*) => {
                $(c.$counter.add(hw.$hw_field);)*
            };
        }
        for_each_hw_u64_counter!(add_hw_u64);

        let add_scaled = |dst: &AtomicCounter, val: f64, scale: f64| {
            if val.is_finite() && val > 0.0 {
                dst.add((val * scale).min(1e15).round() as u64);
            }
        };
        macro_rules! add_wf_us {
            ($(($counter:ident, $rec_field:ident, $_name:literal, $_help:literal),)*) => {
                $(add_scaled(&c.$counter, rec.$rec_field, 1e3);)*
            };
        }
        for_each_waterfall_stage!(add_wf_us);
        add_scaled(&c.cpu_utime_us_total, hw.cpu_utime_ms, 1e3);
        add_scaled(&c.cpu_stime_us_total, hw.cpu_stime_ms, 1e3);
        add_scaled(&c.gpu_joules_uj_total, hw.gpu_joules, 1e6);
        if rec.spec_verify_rounds > 0 {
            self.state
                .gauges
                .eplb_swaps_per_round
                .set((rec.decode_promotions as f64) / (rec.spec_verify_rounds as f64));
        }
        for (slot, &cnt) in self.state.spec_draft_k_total.iter().zip(&rec.k_hist) {
            slot.add(cnt);
        }
        for (slot, &cnt) in self
            .state
            .accept_len_hist_total
            .iter()
            .zip(&rec.hw.accept_len_hist)
        {
            slot.add(cnt);
        }
        if rec.cache_tier >= 0 {
            self.record_prefix_cache_tier(rec.cache_tier);
        }

        self.observe_latencies(&rec);

        let mut guard = lock(&self.state.mu);
        guard.1.push_back(rec);
        while guard.1.len() > Self::MAX_RECENT_REQUESTS {
            guard.1.pop_front();
        }
    }

    fn observe_latencies(&self, rec: &CompletedRequestRecord) {
        let (g, h, hw) = (&self.state.gauges, &self.state.hist, &rec.hw);
        if rec.ttft_ms > 0.0 {
            g.ttft_ms.set(rec.ttft_ms);
            h.ttft_s.observe(rec.ttft_ms * 1e-3);
        }
        if rec.decode_tok_s > 0.0 {
            g.decode_tok_s.set(rec.decode_tok_s);
        }
        if rec.finish_reason != "error" {
            g.accept_rate.set(rec.accept_rate.clamp(0.0, 1.0));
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
            dst.set_clamped_non_neg(val, hi);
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
            dst.set_if_pos(val);
        }
        if hw.eplb_hits_before_eviction.is_finite() && hw.eplb_hits_before_eviction >= 0.0 {
            g.eplb_hits_before_eviction
                .set(hw.eplb_hits_before_eviction);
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
            h.tpot_s.observe(tpot_s);
        }
        if rec.queue_wait_ms >= 0.0 {
            h.queue_s.observe(rec.queue_wait_ms * 1e-3);
        }
        for (hist, val) in [
            (&h.duration_s, rec.wall_s),
            (&h.prefill_s, rec.prefill_ms * 1e-3),
            (&h.decode_s, rec.decode_ms * 1e-3),
            (&h.prompt_tokens, rec.prompt_tokens as f64),
        ] {
            if val > 0.0 {
                hist.observe(val);
            }
        }
        if rec.gen_tokens > 0 {
            h.generation_tokens.observe(rec.gen_tokens as f64);
        }
    }

    /// Number of currently active requests.
    #[must_use]
    pub fn active_requests(&self) -> i64 {
        self.state.active_requests.load(Ordering::Relaxed)
    }

    /// Elapsed seconds for the current active request (`0.0` when idle).
    #[must_use]
    pub fn active_elapsed_s(&self) -> f64 {
        self.state.active_summary().elapsed_s
    }

    /// Live decode tokens/second for the current active request.
    #[must_use]
    pub fn active_live_tok_s(&self) -> f64 {
        lock(&self.state.active)
            .values()
            .map(|e| e.live_tok_s)
            .sum()
    }

    /// Samples host/GPU sysfs telemetry (cached for 1s unless `force_refresh`).
    #[must_use]
    pub fn sample_host_telemetry(&self, force_refresh: bool) -> HostTelemetry {
        self.state.sample_host(force_refresh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_requests_isolate_itl_and_live_tok_s() {
        let m = ServerMetrics::new(ModelRuntimeInfo::default(), TelemetryProbePaths::default());

        m.begin_request_at_ns("req-a", 128, 0, 1_000_000);
        m.begin_request_at_ns("req-b", 256, 64, 5_000_000);
        assert_eq!(m.active_requests(), 2);

        m.on_active_tokens_at_ns("req-a", 1, None, 10_000_000);
        m.on_active_tokens_at_ns("req-b", 1, None, 15_000_000);
        assert_eq!(m.state.hist.itl_s.count(), 0);

        m.on_active_tokens_at_ns("req-b", 1, None, 35_000_000);
        m.on_active_tokens_at_ns("req-a", 2, None, 60_000_000);
        assert_eq!(m.state.hist.itl_s.count(), 2);
        assert!((m.state.hist.itl_s.sum() - 0.070).abs() < 1e-9);
        assert!((m.active_live_tok_s() - 90.0).abs() < 1e-6);

        m.end_request_with_id("req-a", CompletedRequestRecord::default());
        assert_eq!(m.active_requests(), 1);
        assert!((m.active_live_tok_s() - 50.0).abs() < 1e-6);

        m.cancel_request("req-b");
        assert_eq!(m.active_requests(), 0);
        assert_eq!(m.active_live_tok_s(), 0.0);
    }
}
