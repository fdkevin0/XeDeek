//! OpenAI-compatible Axum HTTP/SSE inference server, daemon lifecycle state machine,
//! UDS control plane, internal runner UDS protocol, and GPU-agnostic [`InferenceEngine`] trait.
//!
//! Enforces `#![forbid(unsafe_code)]`, decouples HTTP/SSE I/O from GPU execution
//! via bounded [`tokio::sync::mpsc`] token streams, and integrates
//! `xedeek-hf` (`tokenizer` + `vision`) and `xedeek-runtime` (`api`, `sampler`, `telemetry`).
//!
//! # Example
//!
//! ```
//! use xedeek_server::SessionConfig;
//!
//! let cfg = SessionConfig {
//!     max_ctx: 16_384,
//!     max_batch_size: 4,
//!     ..SessionConfig::default()
//! };
//! assert_eq!(cfg.max_ctx, 16_384);
//! assert_eq!(cfg.max_batch_size, 4);
//! ```

#![forbid(unsafe_code)]
#![warn(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod assistant_cache;
pub mod daemon;
pub mod engine_trait;
mod forensics;
pub mod openai;
pub mod routes;
pub mod sse;
pub mod timings;

pub use daemon::{control_routes, lifecycle, runner_proto, session};

pub use assistant_cache::{find_earliest_stop, AssistantTokenCache, StopHoldback};
pub use control_routes::{
    bind_control_uds, build_control_router, serve_control_uds_listener, DaemonModelEntry,
    DaemonModelsResponse, DaemonStatusResponse, ReloadConfigResponse, UdsHttpClient,
    UdsNdjsonStream, UnloadResponse,
};
pub use engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    MultimodalPayload, MultimodalSpanKey, PromptCachePlan, ResponseFormatMode, TokenBatch,
    TokenLogprob, MAX_TOP_LOGPROBS, MIN_PREFIX_CHECKPOINT_TOKENS,
};
pub use lifecycle::{
    xdg_config_loader, ConfigLoader, DaemonState, LifecycleError, LifecycleHandle,
    LifecycleProgressEvent, LoadRequest, ReloadConfigResult, RunnerBackend, RunnerControl,
    RunnerExit, RunnerSpawnRequest, SpawnedRunner, UnloadRequest,
};
pub use routes::{
    build_daemon_router, build_daemon_router_with_cors, serve_daemon_tcp, CorsPolicy,
};
pub use runner_proto::{
    serve_internal_runner_uds, GenerateStreamFrame, InternalRunnerState, RunnerReadyInfo,
    UdsRunnerClient,
};
pub use session::{
    ModelSession, SessionConfig, VisionBackend, VisionBackendError, VisionEncodeCoordinator,
    DEFAULT_VIT_MAX_CONCURRENT, DEFAULT_VIT_MAX_QUEUED,
};

pub(crate) fn lock_unpoison<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn read_unpoison<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn write_unpoison<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
