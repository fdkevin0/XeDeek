//! Server runtime metrics store and atomic request-lifecycle tracking.

use std::sync::Arc;

use serde_json::Value;

use crate::telemetry::host_probe::{HostTelemetry, TelemetryProbePaths};
use crate::telemetry::metrics_state::{MetricsState, MAX_RECENT_REQUESTS};
use crate::telemetry::metrics_types::{
    CompletedRequestRecord, DaemonLifecycleSnapshot, ModelRuntimeInfo, RuntimeStatus,
};

/// Central observability store backing `/metrics` (Prometheus) and `/api/metrics` (JSON).
#[derive(Debug)]
pub struct ServerMetrics {
    state: Arc<MetricsState>,
    registry: prometheus_client::registry::Registry,
}

impl ServerMetrics {
    /// Maximum recent completed requests kept for the dashboard table.
    pub const MAX_RECENT_REQUESTS: usize = MAX_RECENT_REQUESTS;
    /// TTFT Prometheus histogram buckets (seconds).
    pub const TTFT_BUCKETS: [f64; 12] = crate::telemetry::metrics_state::TTFT_BUCKETS;
    /// TPOT Prometheus histogram buckets (seconds).
    pub const TPOT_BUCKETS: [f64; 15] = crate::telemetry::metrics_state::TPOT_BUCKETS;
    /// Inter-batch token emission latency Prometheus histogram buckets (seconds).
    pub const ITL_BUCKETS: [f64; 12] = crate::telemetry::metrics_state::ITL_BUCKETS;
    /// Phase duration Prometheus histogram buckets (seconds).
    pub const PHASE_BUCKETS: [f64; 13] = crate::telemetry::metrics_state::PHASE_BUCKETS;
    /// Prompt length Prometheus histogram buckets (tokens).
    pub const PROMPT_TOKEN_BUCKETS: [f64; 13] =
        crate::telemetry::metrics_state::PROMPT_TOKEN_BUCKETS;
    /// Generation length Prometheus histogram buckets (tokens).
    pub const GEN_TOKEN_BUCKETS: [f64; 12] = crate::telemetry::metrics_state::GEN_TOKEN_BUCKETS;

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
        let state = Arc::new(MetricsState::new(
            info,
            probe_paths,
            Box::new(status_provider),
        ));
        let registry = crate::telemetry::prometheus::build_registry(Arc::clone(&state));
        Self { state, registry }
    }

    /// Updates the runtime metadata snapshot.
    pub fn set_runtime_info(&self, info: ModelRuntimeInfo) {
        self.state.set_runtime_info(info);
    }

    /// Returns a clone of the current [`ModelRuntimeInfo`].
    #[must_use]
    pub fn runtime_info(&self) -> ModelRuntimeInfo {
        self.state.runtime_info()
    }

    /// Replaces the probed host filesystem paths (useful for unit tests).
    pub fn set_probe_paths(&self, paths: TelemetryProbePaths) {
        self.state.set_probe_paths(paths);
    }

    /// Returns a clone of the currently configured [`TelemetryProbePaths`].
    #[must_use]
    pub fn probe_paths(&self) -> TelemetryProbePaths {
        self.state.probe_paths()
    }

    /// Updates the daemon lifecycle snapshot exposed via `/api/metrics` and `/metrics`.
    pub fn set_daemon_lifecycle(&self, snapshot: DaemonLifecycleSnapshot) {
        self.state.set_daemon_lifecycle(snapshot);
    }

    /// Returns a clone of the current [`DaemonLifecycleSnapshot`].
    #[must_use]
    pub fn daemon_lifecycle(&self) -> DaemonLifecycleSnapshot {
        self.state.daemon_lifecycle()
    }

    /// Binds telemetry to a newly started model session and optional isolated runner PID.
    ///
    /// Resets session-scoped histograms, request/token/spec/hardware counters, recent request
    /// history, and `last_*` gauges to prevent cross-model contamination across hot-swaps while
    /// preserving process-level daemon uptime and HTTP rejection totals. Updates
    /// [`ModelRuntimeInfo`], switches `/proc` probes to [`TelemetryProbePaths::for_pid`] when
    /// `runner_pid` is `Some(pid)` (or [`TelemetryProbePaths::default`] when `None`), and installs
    /// an optional per-session prewarm completion probe while preserving the base
    /// [`RuntimeStatus`] provider.
    pub fn on_session_started(
        &self,
        info: ModelRuntimeInfo,
        runner_pid: Option<u32>,
        prewarm_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    ) {
        self.state
            .on_session_started(info, runner_pid, prewarm_probe);
    }

    /// Sets the active session's total KV cache token capacity (e.g. `max_ctx * max_batch_size`)
    /// used to derive `xedeek_kv_cache_usage_ratio`. When `0`, falls back to `info.max_ctx`.
    pub fn set_kv_cache_capacity_tokens(&self, capacity_tokens: u64) {
        self.state.set_kv_cache_capacity_tokens(capacity_tokens);
    }

    /// Detaches telemetry from a stopped model session.
    ///
    /// Resets [`ModelRuntimeInfo`] to unloaded/zeroed defaults, resets per-request `last_*`
    /// gauges, clears any stale active request entries, clears per-session prewarm probes,
    /// and switches probes to [`TelemetryProbePaths::host_only`].
    pub fn on_session_stopped(&self) {
        self.state.on_session_stopped();
    }

    /// Returns whether background mmap page-cache prewarming has completed.
    #[must_use]
    pub fn prewarm_complete(&self) -> bool {
        self.state.prewarm_complete()
    }

    /// Marks the start of an active inference request tracked under `request_id`.
    pub fn begin_request_with_id(
        &self,
        request_id: &str,
        prompt_tokens: usize,
        cached_tokens: i32,
    ) {
        self.state
            .begin_request_with_id(request_id, prompt_tokens, cached_tokens);
    }

    /// Updates cached token count for the active request tracked under `request_id`.
    pub fn set_active_cached_tokens_for(&self, request_id: &str, cached_tokens: i32) {
        self.state
            .set_active_cached_tokens_for(request_id, cached_tokens);
    }

    /// Removes an active request entry without recording completion metrics (e.g. abrupt drop).
    pub fn cancel_request(&self, request_id: &str) {
        self.state.cancel_request(request_id);
    }

    /// Increments the queued-request counter and returns the previous count.
    pub fn inc_queued_requests(&self) -> i64 {
        self.state.inc_queued_requests()
    }

    /// Saturating decrement of the queued-request counter.
    pub fn dec_queued_requests(&self) {
        self.state.dec_queued_requests();
    }

    /// Returns the number of queued requests waiting for GPU execution.
    #[must_use]
    pub fn queued_requests(&self) -> i64 {
        self.state.queued_requests()
    }

    /// Records a pre-inference HTTP rejection (`400`, `429`, or `503`).
    pub fn record_http_rejection(&self, status_code: u16) {
        self.state.record_http_rejection(status_code);
    }

    /// Records a prefix-cache lookup tier outcome (`0`=miss, `1`=l1, `2`=l2, `3`=l3).
    pub fn record_prefix_cache_tier(&self, tier: i32) {
        self.state.record_prefix_cache_tier(tier);
    }

    /// Updates L3 NVMe persistent prefix-cache statistics.
    pub fn update_l3_cache_stats(&self, hits: u64, entries: u64, disk_bytes: u64) {
        self.state.update_l3_cache_stats(hits, entries, disk_bytes);
    }

    /// Records live token progress for the in-flight request tracked under `request_id`.
    pub fn on_active_tokens_for(
        &self,
        request_id: &str,
        delta_tokens: usize,
        elapsed_s_override: Option<f64>,
    ) {
        self.state
            .on_active_tokens_for(request_id, delta_tokens, elapsed_s_override);
    }

    /// Finalizes a completed request tracked under `request_id`.
    pub fn end_request_with_id(&self, request_id: &str, rec: CompletedRequestRecord) {
        self.state.end_request_with_id(request_id, rec);
    }

    /// Number of currently active requests.
    #[must_use]
    pub fn active_requests(&self) -> i64 {
        self.state.active_requests()
    }

    /// Elapsed seconds for the current active request (`0.0` when idle).
    #[must_use]
    pub fn active_elapsed_s(&self) -> f64 {
        self.state.active_elapsed_s()
    }

    /// Live decode tokens/second for the current active request.
    #[must_use]
    pub fn active_live_tok_s(&self) -> f64 {
        self.state.active_live_tok_s()
    }

    /// Samples host/GPU sysfs telemetry (cached for 1s unless `force_refresh`).
    #[must_use]
    pub fn sample_host_telemetry(&self, force_refresh: bool) -> HostTelemetry {
        self.state.sample_host_telemetry(force_refresh)
    }

    /// Renders Prometheus text exposition via `prometheus-client`.
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(8192);
        let _ = prometheus_client::encoding::text::encode_registry(&mut out, &self.registry);
        out
    }

    /// Renders the JSON payload consumed by `dashboard.html` at `/api/metrics`.
    #[must_use]
    pub fn render_json(&self) -> Value {
        crate::telemetry::dashboard_json::render_dashboard_json(&self.state)
    }
}
