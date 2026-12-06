//! Safe Rust telemetry, Prometheus exposition, host/GPU sysfs probing, embedded
//! observability dashboard HTML, and async rotating JSONL session logging.
//!
//! Enforces `#![forbid(unsafe_code)]` and uses [`prometheus_client`] for
//! OpenMetrics/Prometheus text rendering.
//!
//! # Example
//!
//! ```
//! use xedeek_runtime::telemetry::{
//!     CompletedRequestRecord, ModelRuntimeInfo, ServerMetrics, TelemetryProbePaths,
//!     DASHBOARD_HTML,
//! };
//!
//! assert!(DASHBOARD_HTML.contains("XeDeek Observability"));
//! let metrics = ServerMetrics::new(ModelRuntimeInfo::default(), TelemetryProbePaths::default());
//! metrics.begin_request_with_id("req-1", 128, 64);
//! metrics.end_request_with_id("req-1", CompletedRequestRecord {
//!     prompt_tokens: 128,
//!     cached_tokens: 64,
//!     gen_tokens: 16,
//!     ttft_ms: 25.0,
//!     decode_tok_s: 80.0,
//!     ..Default::default()
//! });
//! let prom = metrics.render_prometheus();
//! assert!(prom.contains("xedeek_requests_total{model=\"xedeek\",finish_reason=\"stop\"} 1"));
//! ```

mod dashboard_json;
pub mod histogram;
pub mod host_probe;
pub mod hw_cost;
mod log_rotation;
pub mod metrics;
mod metrics_state;
pub mod metrics_types;
pub mod proc_probe;
mod prometheus;
pub mod prompt_tracker;
pub mod session_log;
mod sysfs_probe;

/// Embedded observability dashboard HTML served at `/` and `/dashboard`.
pub const DASHBOARD_HTML: &str = include_str!("../../assets/dashboard.html");

pub use histogram::AtomicHistogram;
pub use host_probe::{global_host_prober, HostProber, HostTelemetry, TelemetryProbePaths};
pub use hw_cost::{round_metric, HardwareCostMetrics};
pub use metrics::ServerMetrics;
pub use metrics_types::{
    cache_tier_name, compute_submit_gap_ms, format_telemetry_diag, CompletedRequestRecord,
    DaemonLifecycleSnapshot, DaemonStateKind, ModelRuntimeInfo, RuntimeStatus,
    REDACTED_DAEMON_ERROR,
};
pub use proc_probe::{snapshot_request_from_paths, RequestResourceSnapshot};
pub use prompt_tracker::{fnv1a_32, LcpResult, RecentPromptTracker};
pub use session_log::{
    current_utc_date, format_utc_rfc3339, timestamp_iso8601_utc, SessionLogger, SessionRecord,
};
pub use sysfs_probe::{parse_drm_fdinfo_size, probe_drm_fdinfo, DrmFdinfoSnapshot};
