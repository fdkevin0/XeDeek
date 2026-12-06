//! Runtime contracts, deterministic sampling, and observability telemetry for XeDeek.
//!
//! Consolidates three tightly-coupled GPU-agnostic layers under `#![forbid(unsafe_code)]`:
//! - [`api`]: async [`api::InferenceEngine`] trait and request/metric DTOs.
//! - [`sampler`]: NaN-safe deterministic token sampling, penalties, top-k/top-p, JSON-schema
//!   constraints, and Leviathan speculative verification.
//! - [`telemetry`]: lock-free Prometheus metrics, host/GPU sysfs probes, embedded dashboard HTML,
//!   and rotating JSONL session logging.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod api;
pub mod sampler;
pub mod telemetry;

pub use api::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    PromptCachePlan, TokenBatch, MIN_PREFIX_CHECKPOINT_TOKENS,
};
pub use sampler::{
    compute_token_logprob, validate_json_schema, DraftDist, ResponseFormatMode, SamplingParams,
    SamplingParamsError, SpecVerifyResult, StructuredOutputError, StructuredOutputFactory,
    StructuredOutputMask, TokenLogprob, TokenSampler, MAX_TOP_LOGPROBS,
};
pub use telemetry::{
    cache_tier_name, compute_submit_gap_ms, current_utc_date, fnv1a_32, format_telemetry_diag,
    format_utc_rfc3339, global_host_prober, parse_drm_fdinfo_size, probe_drm_fdinfo, round_metric,
    snapshot_request_from_paths, timestamp_iso8601_utc, AtomicHistogram, CompletedRequestRecord,
    DaemonLifecycleSnapshot, DaemonStateKind, DrmFdinfoSnapshot, HardwareCostMetrics, HostProber,
    HostTelemetry, LcpResult, ModelRuntimeInfo, RecentPromptTracker, RequestResourceSnapshot,
    RuntimeStatus, ServerMetrics, SessionLogger, SessionRecord, TelemetryProbePaths,
    DASHBOARD_HTML,
};
