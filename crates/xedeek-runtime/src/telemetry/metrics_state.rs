//! Internal atomic state container for [`crate::telemetry::metrics::ServerMetrics`].

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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

pub(crate) struct MetricsHistograms {
    pub(crate) ttft_s: Arc<AtomicHistogram<12>>,
    pub(crate) tpot_s: Arc<AtomicHistogram<15>>,
    pub(crate) itl_s: Arc<AtomicHistogram<12>>,
    pub(crate) duration_s: Arc<AtomicHistogram<13>>,
    pub(crate) queue_s: Arc<AtomicHistogram<13>>,
    pub(crate) prefill_s: Arc<AtomicHistogram<13>>,
    pub(crate) decode_s: Arc<AtomicHistogram<13>>,
    pub(crate) prompt_tokens: Arc<AtomicHistogram<13>>,
    pub(crate) generation_tokens: Arc<AtomicHistogram<12>>,
}

/// Shared atomic counter/gauge snapshot captured once for both Prometheus `/metrics`
/// and `/api/metrics` dashboard JSON.
pub(crate) struct MetricsCoreSnapshot {
    pub(crate) host: HostTelemetry,
    pub(crate) info: ModelRuntimeInfo,
    pub(crate) daemon: DaemonLifecycleSnapshot,
    pub(crate) active_requests: i64,
    pub(crate) queued_requests: i64,
    pub(crate) active_live_tok_s: f64,
    pub(crate) req_stop: u64,
    pub(crate) req_tool_calls: u64,
    pub(crate) req_length: u64,
    pub(crate) req_disconnect: u64,
    pub(crate) req_error: u64,
    pub(crate) http_rejections_400: u64,
    pub(crate) http_rejections_429: u64,
    pub(crate) http_rejections_503: u64,
    pub(crate) prompt_tokens_total: u64,
    pub(crate) cached_tokens_total: u64,
    pub(crate) generated_tokens_total: u64,
    pub(crate) spec_proposed_tokens_total: u64,
    pub(crate) spec_accepted_tokens_total: u64,
    pub(crate) spec_verify_rounds_total: u64,
    pub(crate) spec_draft_k: [u64; 8],
    pub(crate) accept_len_hist: [u64; 9],
    pub(crate) kv_cache_usage_ratio: f64,
    pub(crate) last_adaptive_k_rls_slope_ms: f64,
    pub(crate) verify_route_wait_us_total: u64,
    pub(crate) verify_cpu_cold_us_total: u64,
    pub(crate) draft_us_total: u64,
    pub(crate) lm_head_us_total: u64,
    pub(crate) commit_us_total: u64,
    pub(crate) submit_gap_us_total: u64,
    pub(crate) last_eplb_swaps_per_round: f64,
    pub(crate) last_vram_hit_rate: f64,
    pub(crate) last_l3_prefetch_recall: f64,
    pub(crate) last_ttft_ms: f64,
    pub(crate) last_decode_tok_s: f64,
    pub(crate) last_accept_rate: f64,
    pub(crate) eplb_promotions_total: u64,
    pub(crate) prefix_tier_l1: u64,
    pub(crate) prefix_tier_l2: u64,
    pub(crate) prefix_tier_l3: u64,
    pub(crate) prefix_tier_miss: u64,
    pub(crate) session_log_dropped: u64,
    pub(crate) l3_hits: u64,
    pub(crate) l3_entries: u64,
    pub(crate) l3_disk_bytes: u64,
    pub(crate) nvme_read_bytes_total: u64,
    pub(crate) nvme_write_bytes_total: u64,
    pub(crate) majflt_total: u64,
    pub(crate) ddr5_read_bytes_total: u64,
    pub(crate) pcie_h2d_bytes_total: u64,
    pub(crate) pcie_d2h_bytes_total: u64,
    pub(crate) vram_read_bytes_total: u64,
    pub(crate) cpu_utime_us_total: u64,
    pub(crate) cpu_stime_us_total: u64,
    pub(crate) cpu_nivcsw_total: u64,
    pub(crate) last_cpu_dominated_layers_pct: f64,
    pub(crate) last_max_stall_ms: f64,
    pub(crate) last_batch_cold_dedup_ratio: f64,
    pub(crate) last_eplb_hits_before_eviction: f64,
    pub(crate) last_spin_wait_fallback_rate: f64,
    pub(crate) last_host_ram_gb_s: f64,
    pub(crate) prewarm_complete: bool,
}

pub(crate) struct DashboardSnapshot {
    pub(crate) core: MetricsCoreSnapshot,
    pub(crate) uptime_s: f64,
    pub(crate) recent: Vec<CompletedRequestRecord>,
    pub(crate) active_prompt_tokens: u64,
    pub(crate) active_cached_tokens: u64,
    pub(crate) active_gen_tokens: u64,
    pub(crate) active_elapsed_s: f64,
    pub(crate) last_avg_k: f64,
    pub(crate) last_tokens_per_step: f64,
    pub(crate) ttft_ms_q: [f64; 3],
    pub(crate) tpot_ms_q: [f64; 3],
    pub(crate) itl_ms_q: [f64; 3],
    pub(crate) duration_s_q: [f64; 3],
    pub(crate) queue_ms_q: [f64; 3],
    pub(crate) last_decode_vram_hit_rate: f64,
    pub(crate) last_prefill_vram_hit_rate: f64,
    pub(crate) prefill_promotions_total: u64,
    pub(crate) decode_promotions_total: u64,
    pub(crate) gpu_joules_uj_total: u64,
    pub(crate) last_itl_p95_ms: f64,
}

#[derive(Debug, Default)]
struct AtomicF64 {
    bits: AtomicU64,
}

impl AtomicF64 {
    const fn new(val: f64) -> Self {
        Self {
            bits: AtomicU64::new(val.to_bits()),
        }
    }

    fn load(&self) -> f64 {
        f64::from_bits(self.bits.load(Ordering::Relaxed))
    }

    fn store(&self, val: f64) {
        self.bits.store(val.to_bits(), Ordering::Relaxed);
    }
}

#[derive(Debug, Default)]
struct KvCacheMetrics {
    capacity_tokens: AtomicU64,
}

impl KvCacheMetrics {
    const fn new() -> Self {
        Self {
            capacity_tokens: AtomicU64::new(0),
        }
    }

    fn set_capacity(&self, capacity_tokens: u64) {
        self.capacity_tokens
            .store(capacity_tokens, Ordering::Relaxed);
    }

    fn reset(&self) {
        self.capacity_tokens.store(0, Ordering::Relaxed);
    }

    fn usage_ratio(&self, active_kv_tokens: u64, fallback_max_ctx: i32) -> f64 {
        let cap = self.capacity_tokens.load(Ordering::Relaxed);
        let effective_cap = if cap > 0 {
            cap
        } else {
            u64::try_from(fallback_max_ctx).unwrap_or(0)
        };
        if effective_cap > 0 {
            ((active_kv_tokens as f64) / (effective_cap as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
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
    req_stop: AtomicU64,
    req_tool_calls: AtomicU64,
    req_length: AtomicU64,
    req_disconnect: AtomicU64,
    req_error: AtomicU64,
    http_rejections_400: AtomicU64,
    http_rejections_429: AtomicU64,
    http_rejections_503: AtomicU64,
    prompt_tokens_total: AtomicU64,
    cached_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    spec_proposed_tokens_total: AtomicU64,
    spec_accepted_tokens_total: AtomicU64,
    spec_verify_rounds_total: AtomicU64,
    spec_draft_k_total: [AtomicU64; 9],
    verify_route_wait_us_total: AtomicU64,
    verify_cpu_cold_us_total: AtomicU64,
    draft_us_total: AtomicU64,
    lm_head_us_total: AtomicU64,
    commit_us_total: AtomicU64,
    submit_gap_us_total: AtomicU64,
    prefix_tier_l1: AtomicU64,
    prefix_tier_l2: AtomicU64,
    prefix_tier_l3: AtomicU64,
    prefix_tier_miss: AtomicU64,
    eplb_promotions_total: AtomicU64,
    prefill_promotions_total: AtomicU64,
    decode_promotions_total: AtomicU64,
    l3_hits: AtomicU64,
    l3_entries: AtomicU64,
    l3_disk_bytes: AtomicU64,
    last_ttft_ms: AtomicF64,
    last_decode_tok_s: AtomicF64,
    last_accept_rate: AtomicF64,
    last_vram_hit_rate: AtomicF64,
    last_decode_vram_hit_rate: AtomicF64,
    last_prefill_vram_hit_rate: AtomicF64,
    last_avg_k: AtomicF64,
    last_tokens_per_step: AtomicF64,
    last_eplb_swaps_per_round: AtomicF64,
    last_adaptive_k_rls_slope_ms: AtomicF64,
    last_l3_prefetch_recall: AtomicF64,
    nvme_read_bytes_total: AtomicU64,
    nvme_write_bytes_total: AtomicU64,
    majflt_total: AtomicU64,
    ddr5_read_bytes_total: AtomicU64,
    pcie_h2d_bytes_total: AtomicU64,
    pcie_d2h_bytes_total: AtomicU64,
    vram_read_bytes_total: AtomicU64,
    gpu_joules_uj_total: AtomicU64,
    cpu_utime_us_total: AtomicU64,
    cpu_stime_us_total: AtomicU64,
    cpu_nivcsw_total: AtomicU64,
    accept_len_hist_total: [AtomicU64; 9],
    last_cpu_dominated_layers_pct: AtomicF64,
    last_itl_p95_ms: AtomicF64,
    last_max_stall_ms: AtomicF64,
    last_batch_cold_dedup_ratio: AtomicF64,
    last_eplb_hits_before_eviction: AtomicF64,
    last_spin_wait_fallback_rate: AtomicF64,
    last_host_ram_gb_s: AtomicF64,
    hist_ttft_s: Arc<AtomicHistogram<12>>,
    hist_tpot_s: Arc<AtomicHistogram<15>>,
    hist_itl_s: Arc<AtomicHistogram<12>>,
    hist_duration_s: Arc<AtomicHistogram<13>>,
    hist_queue_s: Arc<AtomicHistogram<13>>,
    hist_prefill_s: Arc<AtomicHistogram<13>>,
    hist_decode_s: Arc<AtomicHistogram<13>>,
    hist_prompt_tokens: Arc<AtomicHistogram<13>>,
    hist_generation_tokens: Arc<AtomicHistogram<12>>,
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
            daemon: Mutex::new(DaemonLifecycleSnapshot::default()),
            active: Mutex::new(HashMap::new()),
            prober: HostProber::new(probe_paths),
            status_provider,
            prewarm_probe_override: Mutex::new(None),
            active_requests: AtomicI64::new(0),
            queued_requests: AtomicI64::new(0),
            kv_cache: KvCacheMetrics::new(),
            req_stop: AtomicU64::new(0),
            req_tool_calls: AtomicU64::new(0),
            req_length: AtomicU64::new(0),
            req_disconnect: AtomicU64::new(0),
            req_error: AtomicU64::new(0),
            http_rejections_400: AtomicU64::new(0),
            http_rejections_429: AtomicU64::new(0),
            http_rejections_503: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            cached_tokens_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            spec_proposed_tokens_total: AtomicU64::new(0),
            spec_accepted_tokens_total: AtomicU64::new(0),
            spec_verify_rounds_total: AtomicU64::new(0),
            spec_draft_k_total: std::array::from_fn(|_| AtomicU64::new(0)),
            verify_route_wait_us_total: AtomicU64::new(0),
            verify_cpu_cold_us_total: AtomicU64::new(0),
            draft_us_total: AtomicU64::new(0),
            lm_head_us_total: AtomicU64::new(0),
            commit_us_total: AtomicU64::new(0),
            submit_gap_us_total: AtomicU64::new(0),
            prefix_tier_l1: AtomicU64::new(0),
            prefix_tier_l2: AtomicU64::new(0),
            prefix_tier_l3: AtomicU64::new(0),
            prefix_tier_miss: AtomicU64::new(0),
            eplb_promotions_total: AtomicU64::new(0),
            prefill_promotions_total: AtomicU64::new(0),
            decode_promotions_total: AtomicU64::new(0),
            l3_hits: AtomicU64::new(0),
            l3_entries: AtomicU64::new(0),
            l3_disk_bytes: AtomicU64::new(0),
            last_ttft_ms: AtomicF64::new(0.0),
            last_decode_tok_s: AtomicF64::new(0.0),
            last_accept_rate: AtomicF64::new(0.0),
            last_vram_hit_rate: AtomicF64::new(-1.0),
            last_decode_vram_hit_rate: AtomicF64::new(-1.0),
            last_prefill_vram_hit_rate: AtomicF64::new(-1.0),
            last_avg_k: AtomicF64::new(0.0),
            last_tokens_per_step: AtomicF64::new(0.0),
            last_eplb_swaps_per_round: AtomicF64::new(0.0),
            last_adaptive_k_rls_slope_ms: AtomicF64::new(0.0),
            last_l3_prefetch_recall: AtomicF64::new(-1.0),
            nvme_read_bytes_total: AtomicU64::new(0),
            nvme_write_bytes_total: AtomicU64::new(0),
            majflt_total: AtomicU64::new(0),
            ddr5_read_bytes_total: AtomicU64::new(0),
            pcie_h2d_bytes_total: AtomicU64::new(0),
            pcie_d2h_bytes_total: AtomicU64::new(0),
            vram_read_bytes_total: AtomicU64::new(0),
            gpu_joules_uj_total: AtomicU64::new(0),
            cpu_utime_us_total: AtomicU64::new(0),
            cpu_stime_us_total: AtomicU64::new(0),
            cpu_nivcsw_total: AtomicU64::new(0),
            accept_len_hist_total: std::array::from_fn(|_| AtomicU64::new(0)),
            last_cpu_dominated_layers_pct: AtomicF64::new(-1.0),
            last_itl_p95_ms: AtomicF64::new(0.0),
            last_max_stall_ms: AtomicF64::new(0.0),
            last_batch_cold_dedup_ratio: AtomicF64::new(0.0),
            last_eplb_hits_before_eviction: AtomicF64::new(-1.0),
            last_spin_wait_fallback_rate: AtomicF64::new(-1.0),
            last_host_ram_gb_s: AtomicF64::new(0.0),
            hist_ttft_s: Arc::new(AtomicHistogram::new(TTFT_BUCKETS)),
            hist_tpot_s: Arc::new(AtomicHistogram::new(TPOT_BUCKETS)),
            hist_itl_s: Arc::new(AtomicHistogram::new(ITL_BUCKETS)),
            hist_duration_s: Arc::new(AtomicHistogram::new(PHASE_BUCKETS)),
            hist_queue_s: Arc::new(AtomicHistogram::new(PHASE_BUCKETS)),
            hist_prefill_s: Arc::new(AtomicHistogram::new(PHASE_BUCKETS)),
            hist_decode_s: Arc::new(AtomicHistogram::new(PHASE_BUCKETS)),
            hist_prompt_tokens: Arc::new(AtomicHistogram::new(PROMPT_TOKEN_BUCKETS)),
            hist_generation_tokens: Arc::new(AtomicHistogram::new(GEN_TOKEN_BUCKETS)),
        }
    }

    pub(crate) fn histograms(&self) -> MetricsHistograms {
        MetricsHistograms {
            ttft_s: Arc::clone(&self.hist_ttft_s),
            tpot_s: Arc::clone(&self.hist_tpot_s),
            itl_s: Arc::clone(&self.hist_itl_s),
            duration_s: Arc::clone(&self.hist_duration_s),
            queue_s: Arc::clone(&self.hist_queue_s),
            prefill_s: Arc::clone(&self.hist_prefill_s),
            decode_s: Arc::clone(&self.hist_decode_s),
            prompt_tokens: Arc::clone(&self.hist_prompt_tokens),
            generation_tokens: Arc::clone(&self.hist_generation_tokens),
        }
    }

    pub(crate) fn set_kv_cache_capacity_tokens(&self, capacity_tokens: u64) {
        self.kv_cache.set_capacity(capacity_tokens);
    }

    pub(crate) fn set_runtime_info(&self, info: ModelRuntimeInfo) {
        let model_changed = {
            let mut guard = self
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        self.mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0
            .clone()
    }

    pub(crate) fn set_probe_paths(&self, paths: TelemetryProbePaths) {
        self.prober.set_paths(paths);
    }

    pub(crate) fn probe_paths(&self) -> TelemetryProbePaths {
        self.prober.paths()
    }

    pub(crate) fn set_daemon_lifecycle(&self, snapshot: DaemonLifecycleSnapshot) {
        *self
            .daemon
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = snapshot;
    }

    pub(crate) fn daemon_lifecycle(&self) -> DaemonLifecycleSnapshot {
        self.daemon
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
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
            let mut guard = self
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0 = info;
            guard.1.clear();
        }
        self.reset_session_atomics();
        let paths =
            runner_pid.map_or_else(TelemetryProbePaths::default, TelemetryProbePaths::for_pid);
        self.prober.set_paths(paths);
        *self
            .prewarm_probe_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = prewarm_probe;
    }

    pub(crate) fn on_session_stopped(&self) {
        self.set_runtime_info(ModelRuntimeInfo {
            model_name: String::new(),
            ..ModelRuntimeInfo::default()
        });
        {
            let mut active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.clear();
            self.active_requests.store(0, Ordering::Relaxed);
        }
        self.kv_cache.reset();
        self.reset_last_gauges();
        *self
            .prewarm_probe_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.prober.set_paths(TelemetryProbePaths::host_only());
    }

    /// Resets all per-session histograms, request/token/spec/hardware counters, active table,
    /// and `last_*` gauges while preserving daemon-level uptime and HTTP rejection totals.
    fn reset_session_atomics(&self) {
        {
            let mut active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.clear();
            self.active_requests.store(0, Ordering::Relaxed);
        }
        self.kv_cache.reset();
        self.req_stop.store(0, Ordering::Relaxed);
        self.req_tool_calls.store(0, Ordering::Relaxed);
        self.req_length.store(0, Ordering::Relaxed);
        self.req_disconnect.store(0, Ordering::Relaxed);
        self.req_error.store(0, Ordering::Relaxed);
        self.prompt_tokens_total.store(0, Ordering::Relaxed);
        self.cached_tokens_total.store(0, Ordering::Relaxed);
        self.generated_tokens_total.store(0, Ordering::Relaxed);
        self.spec_proposed_tokens_total.store(0, Ordering::Relaxed);
        self.spec_accepted_tokens_total.store(0, Ordering::Relaxed);
        self.spec_verify_rounds_total.store(0, Ordering::Relaxed);
        for slot in &self.spec_draft_k_total {
            slot.store(0, Ordering::Relaxed);
        }
        for slot in &self.accept_len_hist_total {
            slot.store(0, Ordering::Relaxed);
        }
        self.verify_route_wait_us_total.store(0, Ordering::Relaxed);
        self.verify_cpu_cold_us_total.store(0, Ordering::Relaxed);
        self.draft_us_total.store(0, Ordering::Relaxed);
        self.lm_head_us_total.store(0, Ordering::Relaxed);
        self.commit_us_total.store(0, Ordering::Relaxed);
        self.submit_gap_us_total.store(0, Ordering::Relaxed);
        self.prefix_tier_l1.store(0, Ordering::Relaxed);
        self.prefix_tier_l2.store(0, Ordering::Relaxed);
        self.prefix_tier_l3.store(0, Ordering::Relaxed);
        self.prefix_tier_miss.store(0, Ordering::Relaxed);
        self.eplb_promotions_total.store(0, Ordering::Relaxed);
        self.prefill_promotions_total.store(0, Ordering::Relaxed);
        self.decode_promotions_total.store(0, Ordering::Relaxed);
        self.l3_hits.store(0, Ordering::Relaxed);
        self.l3_entries.store(0, Ordering::Relaxed);
        self.l3_disk_bytes.store(0, Ordering::Relaxed);
        self.nvme_read_bytes_total.store(0, Ordering::Relaxed);
        self.nvme_write_bytes_total.store(0, Ordering::Relaxed);
        self.majflt_total.store(0, Ordering::Relaxed);
        self.ddr5_read_bytes_total.store(0, Ordering::Relaxed);
        self.pcie_h2d_bytes_total.store(0, Ordering::Relaxed);
        self.pcie_d2h_bytes_total.store(0, Ordering::Relaxed);
        self.vram_read_bytes_total.store(0, Ordering::Relaxed);
        self.gpu_joules_uj_total.store(0, Ordering::Relaxed);
        self.cpu_utime_us_total.store(0, Ordering::Relaxed);
        self.cpu_stime_us_total.store(0, Ordering::Relaxed);
        self.cpu_nivcsw_total.store(0, Ordering::Relaxed);
        self.reset_last_gauges();
        self.hist_ttft_s.reset();
        self.hist_tpot_s.reset();
        self.hist_itl_s.reset();
        self.hist_duration_s.reset();
        self.hist_queue_s.reset();
        self.hist_prefill_s.reset();
        self.hist_decode_s.reset();
        self.hist_prompt_tokens.reset();
        self.hist_generation_tokens.reset();
    }

    fn reset_last_gauges(&self) {
        self.last_ttft_ms.store(0.0);
        self.last_decode_tok_s.store(0.0);
        self.last_accept_rate.store(0.0);
        self.last_vram_hit_rate.store(-1.0);
        self.last_decode_vram_hit_rate.store(-1.0);
        self.last_prefill_vram_hit_rate.store(-1.0);
        self.last_avg_k.store(0.0);
        self.last_tokens_per_step.store(0.0);
        self.last_eplb_swaps_per_round.store(0.0);
        self.last_adaptive_k_rls_slope_ms.store(0.0);
        self.last_l3_prefetch_recall.store(-1.0);
        self.last_cpu_dominated_layers_pct.store(-1.0);
        self.last_itl_p95_ms.store(0.0);
        self.last_max_stall_ms.store(0.0);
        self.last_batch_cold_dedup_ratio.store(0.0);
        self.last_eplb_hits_before_eviction.store(-1.0);
        self.last_spin_wait_fallback_rate.store(-1.0);
        self.last_host_ram_gb_s.store(0.0);
    }

    fn runtime_status(&self) -> RuntimeStatus {
        let mut status = (self.status_provider)();
        let probe = self
            .prewarm_probe_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(probe) = probe {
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
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        active.insert(
            request_id.to_owned(),
            ActiveRequestState {
                prompt_tokens: prompt_tokens as u64,
                cached_tokens: cached_tokens.max(0) as u64,
                gen_tokens: 0,
                start_ns: now_ns.max(1),
                first_tok_ns: 0,
                last_tok_ns: 0,
                first_batch_tokens: 0,
                elapsed_override_s: -1.0,
                live_tok_s: 0.0,
            },
        );
        self.active_requests
            .store(active.len() as i64, Ordering::Relaxed);
    }

    pub(crate) fn set_active_cached_tokens_for(&self, request_id: &str, cached_tokens: i32) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = active.get_mut(request_id) {
            entry.cached_tokens = cached_tokens.max(0) as u64;
        }
    }

    pub(crate) fn cancel_request(&self, request_id: &str) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        active.remove(request_id);
        self.active_requests
            .store(active.len() as i64, Ordering::Relaxed);
    }

    pub(crate) fn inc_queued_requests(&self) -> i64 {
        self.queued_requests.fetch_add(1, Ordering::AcqRel)
    }

    pub(crate) fn dec_queued_requests(&self) {
        let mut cur = self.queued_requests.load(Ordering::Relaxed);
        while cur > 0 {
            match self.queued_requests.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    pub(crate) fn queued_requests(&self) -> i64 {
        self.queued_requests.load(Ordering::Relaxed)
    }

    pub(crate) fn record_http_rejection(&self, status_code: u16) {
        match status_code {
            400 => {
                self.http_rejections_400.fetch_add(1, Ordering::Relaxed);
            }
            429 => {
                self.http_rejections_429.fetch_add(1, Ordering::Relaxed);
            }
            503 => {
                self.http_rejections_503.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    pub(crate) fn record_prefix_cache_tier(&self, tier: i32) {
        match tier {
            0 => {
                self.prefix_tier_miss.fetch_add(1, Ordering::Relaxed);
            }
            1 => {
                self.prefix_tier_l1.fetch_add(1, Ordering::Relaxed);
            }
            2 => {
                self.prefix_tier_l2.fetch_add(1, Ordering::Relaxed);
            }
            3 => {
                self.prefix_tier_l3.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    pub(crate) fn update_l3_cache_stats(&self, hits: u64, entries: u64, disk_bytes: u64) {
        self.l3_hits.store(hits, Ordering::Relaxed);
        self.l3_entries.store(entries, Ordering::Relaxed);
        self.l3_disk_bytes.store(disk_bytes, Ordering::Relaxed);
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
        let mut itl_sample_s: Option<f64> = None;
        {
            let mut active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
                let elapsed_s = ((now_ns - entry.start_ns) as f64 * 1e-9).max(1e-6);
                if total > 1 {
                    entry.live_tok_s = (total as f64) / elapsed_s;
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
            if decode_s > 1e-6 && total > entry.first_batch_tokens {
                entry.live_tok_s = ((total - entry.first_batch_tokens) as f64) / decode_s;
            } else {
                let elapsed_s = ((now_ns - entry.start_ns) as f64 * 1e-9).max(1e-6);
                entry.live_tok_s = (total as f64) / elapsed_s;
            }
        }
        if let Some(itl_s) = itl_sample_s {
            self.hist_itl_s.observe(itl_s);
        }
    }

    pub(crate) fn end_request_with_id(&self, request_id: &str, mut rec: CompletedRequestRecord) {
        {
            let mut active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.remove(request_id);
            self.active_requests
                .store(active.len() as i64, Ordering::Relaxed);
        }

        match rec.finish_reason.as_str() {
            "stop" => {
                self.req_stop.fetch_add(1, Ordering::Relaxed);
            }
            "tool_calls" => {
                self.req_tool_calls.fetch_add(1, Ordering::Relaxed);
            }
            "length" => {
                self.req_length.fetch_add(1, Ordering::Relaxed);
            }
            "disconnect" | "shutdown" => {
                self.req_disconnect.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.req_error.fetch_add(1, Ordering::Relaxed);
            }
        }

        self.prompt_tokens_total
            .fetch_add(rec.prompt_tokens as u64, Ordering::Relaxed);
        if rec.cached_tokens > 0 {
            self.cached_tokens_total
                .fetch_add(rec.cached_tokens as u64, Ordering::Relaxed);
        }
        self.generated_tokens_total
            .fetch_add(rec.gen_tokens as u64, Ordering::Relaxed);
        self.spec_proposed_tokens_total
            .fetch_add(rec.spec_proposed_tokens, Ordering::Relaxed);
        self.spec_accepted_tokens_total
            .fetch_add(rec.spec_accepted_tokens, Ordering::Relaxed);
        self.spec_verify_rounds_total
            .fetch_add(rec.spec_verify_rounds, Ordering::Relaxed);

        let req_promos = rec.prefill_promotions + rec.decode_promotions;
        self.eplb_promotions_total
            .fetch_add(req_promos, Ordering::Relaxed);
        self.prefill_promotions_total
            .fetch_add(rec.prefill_promotions, Ordering::Relaxed);
        self.decode_promotions_total
            .fetch_add(rec.decode_promotions, Ordering::Relaxed);
        if rec.spec_verify_rounds > 0 {
            self.last_eplb_swaps_per_round
                .store((rec.decode_promotions as f64) / (rec.spec_verify_rounds as f64));
        }
        for (k, &cnt) in rec.k_hist.iter().enumerate() {
            if cnt > 0 {
                self.spec_draft_k_total[k].fetch_add(cnt, Ordering::Relaxed);
            }
        }
        if rec.cache_tier >= 0 {
            self.record_prefix_cache_tier(rec.cache_tier);
        }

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
        add_ms_as_us(&self.verify_route_wait_us_total, rec.route_wait_ms);
        add_ms_as_us(&self.verify_cpu_cold_us_total, rec.cpu_cold_ms);
        add_ms_as_us(&self.draft_us_total, rec.draft_ms);
        add_ms_as_us(&self.lm_head_us_total, rec.lm_head_ms);
        add_ms_as_us(&self.commit_us_total, rec.commit_ms);
        add_ms_as_us(&self.submit_gap_us_total, rec.submit_gap_ms);

        self.nvme_read_bytes_total
            .fetch_add(rec.hw.nvme_read_bytes, Ordering::Relaxed);
        self.nvme_write_bytes_total
            .fetch_add(rec.hw.nvme_write_bytes, Ordering::Relaxed);
        self.majflt_total
            .fetch_add(rec.hw.majflt, Ordering::Relaxed);
        self.ddr5_read_bytes_total
            .fetch_add(rec.hw.ddr5_read_bytes, Ordering::Relaxed);
        self.pcie_h2d_bytes_total
            .fetch_add(rec.hw.pcie_h2d_bytes, Ordering::Relaxed);
        self.pcie_d2h_bytes_total
            .fetch_add(rec.hw.pcie_d2h_bytes, Ordering::Relaxed);
        self.vram_read_bytes_total
            .fetch_add(rec.hw.vram_read_bytes, Ordering::Relaxed);
        if rec.hw.gpu_joules.is_finite() && rec.hw.gpu_joules > 0.0 {
            let uj = (rec.hw.gpu_joules * 1e6).min(1e15).round() as u64;
            if uj > 0 {
                self.gpu_joules_uj_total.fetch_add(uj, Ordering::Relaxed);
            }
        }
        add_ms_as_us(&self.cpu_utime_us_total, rec.hw.cpu_utime_ms);
        add_ms_as_us(&self.cpu_stime_us_total, rec.hw.cpu_stime_ms);
        self.cpu_nivcsw_total
            .fetch_add(rec.hw.cpu_nivcsw, Ordering::Relaxed);
        for (a, &cnt) in rec.hw.accept_len_hist.iter().enumerate() {
            if cnt > 0 {
                self.accept_len_hist_total[a].fetch_add(cnt, Ordering::Relaxed);
            }
        }

        self.observe_latencies(&rec);

        let mut guard = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.1.push_back(rec);
        while guard.1.len() > MAX_RECENT_REQUESTS {
            guard.1.pop_front();
        }
    }

    pub(crate) fn active_requests(&self) -> i64 {
        self.active_requests.load(Ordering::Relaxed)
    }

    pub(crate) fn active_live_tok_s(&self) -> f64 {
        let active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        active.values().map(|e| e.live_tok_s).sum()
    }

    pub(crate) fn sample_host_telemetry(&self, force_refresh: bool) -> HostTelemetry {
        self.prober.sample(force_refresh)
    }

    pub(crate) fn active_elapsed_s(&self) -> f64 {
        let now_ns = self.now_ns();
        let active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        active
            .values()
            .map(|e| {
                if e.elapsed_override_s >= 0.0 {
                    e.elapsed_override_s
                } else if e.start_ns > 0 && now_ns > e.start_ns {
                    (now_ns - e.start_ns) as f64 * 1e-9
                } else {
                    0.0
                }
            })
            .fold(0.0f64, f64::max)
    }

    fn capture_core_snapshot(
        &self,
        info: ModelRuntimeInfo,
        active_requests: i64,
        active_live_tok_s: f64,
        active_kv_tokens: u64,
    ) -> MetricsCoreSnapshot {
        let host = self.prober.sample(false);
        let status = self.runtime_status();
        let daemon = self.daemon_lifecycle();
        let spec_draft_k =
            std::array::from_fn(|i| self.spec_draft_k_total[i + 1].load(Ordering::Relaxed));
        let accept_len_hist =
            std::array::from_fn(|i| self.accept_len_hist_total[i].load(Ordering::Relaxed));
        let kv_cache_usage_ratio = self.kv_cache.usage_ratio(active_kv_tokens, info.max_ctx);

        MetricsCoreSnapshot {
            host,
            info,
            daemon,
            active_requests,
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            active_live_tok_s,
            req_stop: self.req_stop.load(Ordering::Relaxed),
            req_tool_calls: self.req_tool_calls.load(Ordering::Relaxed),
            req_length: self.req_length.load(Ordering::Relaxed),
            req_disconnect: self.req_disconnect.load(Ordering::Relaxed),
            req_error: self.req_error.load(Ordering::Relaxed),
            http_rejections_400: self.http_rejections_400.load(Ordering::Relaxed),
            http_rejections_429: self.http_rejections_429.load(Ordering::Relaxed),
            http_rejections_503: self.http_rejections_503.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            cached_tokens_total: self.cached_tokens_total.load(Ordering::Relaxed),
            generated_tokens_total: self.generated_tokens_total.load(Ordering::Relaxed),
            spec_proposed_tokens_total: self.spec_proposed_tokens_total.load(Ordering::Relaxed),
            spec_accepted_tokens_total: self.spec_accepted_tokens_total.load(Ordering::Relaxed),
            spec_verify_rounds_total: self.spec_verify_rounds_total.load(Ordering::Relaxed),
            spec_draft_k,
            accept_len_hist,
            kv_cache_usage_ratio,
            last_adaptive_k_rls_slope_ms: self.last_adaptive_k_rls_slope_ms.load(),
            verify_route_wait_us_total: self.verify_route_wait_us_total.load(Ordering::Relaxed),
            verify_cpu_cold_us_total: self.verify_cpu_cold_us_total.load(Ordering::Relaxed),
            draft_us_total: self.draft_us_total.load(Ordering::Relaxed),
            lm_head_us_total: self.lm_head_us_total.load(Ordering::Relaxed),
            commit_us_total: self.commit_us_total.load(Ordering::Relaxed),
            submit_gap_us_total: self.submit_gap_us_total.load(Ordering::Relaxed),
            last_eplb_swaps_per_round: self.last_eplb_swaps_per_round.load(),
            last_vram_hit_rate: self.last_vram_hit_rate.load(),
            last_l3_prefetch_recall: self.last_l3_prefetch_recall.load(),
            last_ttft_ms: self.last_ttft_ms.load(),
            last_decode_tok_s: self.last_decode_tok_s.load(),
            last_accept_rate: self.last_accept_rate.load(),
            eplb_promotions_total: self.eplb_promotions_total.load(Ordering::Relaxed),
            prefix_tier_l1: self.prefix_tier_l1.load(Ordering::Relaxed),
            prefix_tier_l2: self.prefix_tier_l2.load(Ordering::Relaxed),
            prefix_tier_l3: self.prefix_tier_l3.load(Ordering::Relaxed),
            prefix_tier_miss: self.prefix_tier_miss.load(Ordering::Relaxed),
            session_log_dropped: status.session_log_dropped,
            l3_hits: self.l3_hits.load(Ordering::Relaxed),
            l3_entries: self.l3_entries.load(Ordering::Relaxed),
            l3_disk_bytes: self.l3_disk_bytes.load(Ordering::Relaxed),
            nvme_read_bytes_total: self.nvme_read_bytes_total.load(Ordering::Relaxed),
            nvme_write_bytes_total: self.nvme_write_bytes_total.load(Ordering::Relaxed),
            majflt_total: self.majflt_total.load(Ordering::Relaxed),
            ddr5_read_bytes_total: self.ddr5_read_bytes_total.load(Ordering::Relaxed),
            pcie_h2d_bytes_total: self.pcie_h2d_bytes_total.load(Ordering::Relaxed),
            pcie_d2h_bytes_total: self.pcie_d2h_bytes_total.load(Ordering::Relaxed),
            vram_read_bytes_total: self.vram_read_bytes_total.load(Ordering::Relaxed),
            cpu_utime_us_total: self.cpu_utime_us_total.load(Ordering::Relaxed),
            cpu_stime_us_total: self.cpu_stime_us_total.load(Ordering::Relaxed),
            cpu_nivcsw_total: self.cpu_nivcsw_total.load(Ordering::Relaxed),
            last_cpu_dominated_layers_pct: self.last_cpu_dominated_layers_pct.load(),
            last_max_stall_ms: self.last_max_stall_ms.load(),
            last_batch_cold_dedup_ratio: self.last_batch_cold_dedup_ratio.load(),
            last_eplb_hits_before_eviction: self.last_eplb_hits_before_eviction.load(),
            last_spin_wait_fallback_rate: self.last_spin_wait_fallback_rate.load(),
            last_host_ram_gb_s: self.last_host_ram_gb_s.load(),
            prewarm_complete: status.prewarm_complete,
        }
    }

    pub(crate) fn prometheus_snapshot(&self) -> MetricsCoreSnapshot {
        let info = self.runtime_info();
        let (active_requests, active_live_tok_s, active_kv_tokens) = {
            let active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut live = 0.0f64;
            let mut kv_tokens = 0u64;
            for e in active.values() {
                live += e.live_tok_s;
                kv_tokens = kv_tokens
                    .saturating_add(e.prompt_tokens)
                    .saturating_add(e.gen_tokens);
            }
            (active.len() as i64, live, kv_tokens)
        };
        self.capture_core_snapshot(info, active_requests, active_live_tok_s, active_kv_tokens)
    }

    pub(crate) fn dashboard_snapshot(&self) -> DashboardSnapshot {
        let uptime_s = self.epoch.elapsed().as_secs_f64();
        let (info, recent) = {
            let g = self
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (g.0.clone(), g.1.iter().cloned().collect::<Vec<_>>())
        };
        let (
            active_requests,
            active_prompt_tokens,
            active_cached_tokens,
            active_gen_tokens,
            active_elapsed_s,
            active_live_tok_s,
        ) = {
            let now_ns = self.now_ns();
            let active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut prompt = 0u64;
            let mut cached = 0u64;
            let mut gen_toks = 0u64;
            let mut elapsed = 0.0f64;
            let mut live = 0.0f64;
            for e in active.values() {
                prompt = prompt.saturating_add(e.prompt_tokens);
                cached = cached.saturating_add(e.cached_tokens);
                gen_toks = gen_toks.saturating_add(e.gen_tokens);
                let e_elapsed = if e.elapsed_override_s >= 0.0 {
                    e.elapsed_override_s
                } else if e.start_ns > 0 && now_ns > e.start_ns {
                    (now_ns - e.start_ns) as f64 * 1e-9
                } else {
                    0.0
                };
                elapsed = elapsed.max(e_elapsed);
                live += e.live_tok_s;
            }
            (active.len() as i64, prompt, cached, gen_toks, elapsed, live)
        };
        let active_kv_tokens = active_prompt_tokens.saturating_add(active_gen_tokens);
        let core =
            self.capture_core_snapshot(info, active_requests, active_live_tok_s, active_kv_tokens);

        DashboardSnapshot {
            core,
            uptime_s,
            recent,
            active_prompt_tokens,
            active_cached_tokens,
            active_gen_tokens,
            active_elapsed_s,
            last_avg_k: self.last_avg_k.load(),
            last_tokens_per_step: self.last_tokens_per_step.load(),
            ttft_ms_q: [0.50, 0.95, 0.99].map(|q| self.hist_ttft_s.quantile_ms(q)),
            tpot_ms_q: [0.50, 0.95, 0.99].map(|q| self.hist_tpot_s.quantile_ms(q)),
            itl_ms_q: [0.50, 0.95, 0.99].map(|q| self.hist_itl_s.quantile_ms(q)),
            duration_s_q: [0.50, 0.95, 0.99].map(|q| self.hist_duration_s.quantile(q)),
            queue_ms_q: [0.50, 0.95, 0.99].map(|q| self.hist_queue_s.quantile_ms(q)),
            last_decode_vram_hit_rate: self.last_decode_vram_hit_rate.load(),
            last_prefill_vram_hit_rate: self.last_prefill_vram_hit_rate.load(),
            prefill_promotions_total: self.prefill_promotions_total.load(Ordering::Relaxed),
            decode_promotions_total: self.decode_promotions_total.load(Ordering::Relaxed),
            gpu_joules_uj_total: self.gpu_joules_uj_total.load(Ordering::Relaxed),
            last_itl_p95_ms: self.last_itl_p95_ms.load(),
        }
    }

    fn observe_latencies(&self, rec: &CompletedRequestRecord) {
        if rec.ttft_ms > 0.0 {
            self.last_ttft_ms.store(rec.ttft_ms);
            self.hist_ttft_s.observe(rec.ttft_ms * 1e-3);
        }
        if rec.decode_tok_s > 0.0 {
            self.last_decode_tok_s.store(rec.decode_tok_s);
        }
        if rec.finish_reason != "error" {
            self.last_accept_rate.store(rec.accept_rate.clamp(0.0, 1.0));
        }
        if rec.vram_hit_rate.is_finite() && rec.vram_hit_rate >= 0.0 {
            self.last_vram_hit_rate
                .store(rec.vram_hit_rate.clamp(0.0, 1.0));
        }
        if rec.decode_vram_hit_rate.is_finite() && rec.decode_vram_hit_rate >= 0.0 {
            self.last_decode_vram_hit_rate
                .store(rec.decode_vram_hit_rate.clamp(0.0, 1.0));
        }
        if rec.prefill_vram_hit_rate.is_finite() && rec.prefill_vram_hit_rate >= 0.0 {
            self.last_prefill_vram_hit_rate
                .store(rec.prefill_vram_hit_rate.clamp(0.0, 1.0));
        }
        if rec.avg_k.is_finite() && rec.avg_k > 0.0 {
            self.last_avg_k.store(rec.avg_k);
        }
        if rec.tokens_per_step.is_finite() && rec.tokens_per_step > 0.0 {
            self.last_tokens_per_step.store(rec.tokens_per_step);
        }
        if rec.adaptive_k_rls_slope_ms.is_finite() && rec.adaptive_k_rls_slope_ms > 0.0 {
            self.last_adaptive_k_rls_slope_ms
                .store(rec.adaptive_k_rls_slope_ms);
        }
        if rec.l3_prefetch_recall.is_finite() && rec.l3_prefetch_recall >= 0.0 {
            self.last_l3_prefetch_recall
                .store(rec.l3_prefetch_recall.clamp(0.0, 1.0));
        }
        if rec.host_ram_gb_s.is_finite() && rec.host_ram_gb_s > 0.0 {
            self.last_host_ram_gb_s.store(rec.host_ram_gb_s);
        }
        if rec.hw.cpu_dominated_layers_pct.is_finite() && rec.hw.cpu_dominated_layers_pct >= 0.0 {
            self.last_cpu_dominated_layers_pct
                .store(rec.hw.cpu_dominated_layers_pct.clamp(0.0, 100.0));
        }
        if rec.hw.itl_p95_ms.is_finite() && rec.hw.itl_p95_ms > 0.0 {
            self.last_itl_p95_ms.store(rec.hw.itl_p95_ms);
        }
        if rec.hw.max_stall_ms.is_finite() && rec.hw.max_stall_ms > 0.0 {
            self.last_max_stall_ms.store(rec.hw.max_stall_ms);
        }
        if rec.hw.batch_cold_dedup_ratio.is_finite() && rec.hw.batch_cold_dedup_ratio > 0.0 {
            self.last_batch_cold_dedup_ratio
                .store(rec.hw.batch_cold_dedup_ratio);
        }
        if rec.hw.eplb_hits_before_eviction.is_finite() && rec.hw.eplb_hits_before_eviction >= 0.0 {
            self.last_eplb_hits_before_eviction
                .store(rec.hw.eplb_hits_before_eviction);
        }
        if rec.hw.spin_wait_fallback_rate.is_finite() && rec.hw.spin_wait_fallback_rate >= 0.0 {
            self.last_spin_wait_fallback_rate
                .store(rec.hw.spin_wait_fallback_rate.clamp(0.0, 1.0));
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
            self.hist_tpot_s.observe(tpot_s);
        }
        if rec.wall_s > 0.0 {
            self.hist_duration_s.observe(rec.wall_s);
        }
        if rec.queue_wait_ms >= 0.0 {
            self.hist_queue_s.observe(rec.queue_wait_ms * 1e-3);
        }
        if rec.prefill_ms > 0.0 {
            self.hist_prefill_s.observe(rec.prefill_ms * 1e-3);
        }
        if rec.decode_ms > 0.0 {
            self.hist_decode_s.observe(rec.decode_ms * 1e-3);
        }
        if rec.prompt_tokens > 0 {
            self.hist_prompt_tokens.observe(rec.prompt_tokens as f64);
        }
        if rec.gen_tokens > 0 {
            self.hist_generation_tokens.observe(rec.gen_tokens as f64);
        }
    }
}

fn add_ms_as_us(dst: &AtomicU64, ms: f64) {
    if !ms.is_finite() || ms <= 0.0 {
        return;
    }
    let us = (ms * 1e3).min(1e15).round() as u64;
    if us > 0 {
        dst.fetch_add(us, Ordering::Relaxed);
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

        // Interleave two concurrent B=2 requests using deterministic nanosecond timestamps.
        state.begin_request_with_id_at_ns("req-a", 128, 0, 1_000_000);
        state.begin_request_with_id_at_ns("req-b", 256, 64, 5_000_000);
        assert_eq!(state.active_requests(), 2);

        // First token batches (TTFT boundary — must not emit ITL samples).
        state.on_active_tokens_for_at_ns("req-a", 1, None, 10_000_000);
        state.on_active_tokens_for_at_ns("req-b", 1, None, 15_000_000);
        assert_eq!(state.hist_itl_s.count(), 0);

        // Second batches interleaved: req-b delta = 20ms (1 tok -> 50 tok/s),
        // req-a delta = 50ms (2 toks -> 40 tok/s).
        state.on_active_tokens_for_at_ns("req-b", 1, None, 35_000_000);
        state.on_active_tokens_for_at_ns("req-a", 2, None, 60_000_000);

        assert_eq!(state.hist_itl_s.count(), 2);
        assert!((state.hist_itl_s.sum() - 0.070).abs() < 1e-9);
        assert!((state.active_live_tok_s() - 90.0).abs() < 1e-6);

        // Finishing req-a removes only req-a; req-b stays active with its own rate.
        state.end_request_with_id("req-a", CompletedRequestRecord::default());
        assert_eq!(state.active_requests(), 1);
        assert!((state.active_live_tok_s() - 50.0).abs() < 1e-6);

        // Cancelling req-b cleans up the remaining active entry.
        state.cancel_request("req-b");
        assert_eq!(state.active_requests(), 0);
        assert_eq!(state.active_live_tok_s(), 0.0);
    }
}
