//! Single-writer `LifecycleActor` state machine, [`RunnerBackend`] seam,
//! progress streaming events, and two-tier GPU idle watchdog.

use std::collections::BTreeMap;
use std::future;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use crate::DaemonConfig;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::Instant as TokioInstant;
use tokio_util::sync::CancellationToken;
use xedeek_core::{CoreError, ModelRegistry, ModelSpec};
use xedeek_frontend::tokenizer::ModelTokenizer;
use xedeek_frontend::vision::VisionEmbeddingCache;
use xedeek_runtime::telemetry::{
    DaemonLifecycleSnapshot, DaemonStateKind, ModelRuntimeInfo, RuntimeStatus, ServerMetrics,
    SessionLogger, TelemetryProbePaths,
};
use xedeek_sys::XdgPaths;

use crate::engine_trait::{EmbeddingEngine, EmbeddingModelInfo, InferenceEngine, InferenceError};
use crate::session::{
    ActivityTracker, DaemonServices, ModelSession, SessionConfig, VisionBackend,
    VisionEncodeCoordinator,
};
use crate::{read_unpoison, write_unpoison};

const RUNNER_CONTROL_TIMEOUT: Duration = Duration::from_secs(3);
// Releasing a large model's host and GPU allocations can outlast the shutdown RPC.
// Two bounded attempts still fit within the service's 30-second stop window.
const RUNNER_EXIT_TIMEOUT: Duration = Duration::from_secs(10);

/// Closure returning freshly loaded `(DaemonConfig, ModelRegistry)` on `reload-config`.
pub type ConfigLoader =
    Arc<dyn Fn() -> Result<(DaemonConfig, ModelRegistry), CoreError> + Send + Sync>;

/// Creates a [`ConfigLoader`] reading `daemon.json` and `models.json` from `xdg`.
#[must_use]
pub fn xdg_config_loader(xdg: XdgPaths) -> ConfigLoader {
    Arc::new(move || {
        Ok((
            DaemonConfig::load_or_default(xdg.daemon_config_path())?,
            ModelRegistry::load_or_empty(xdg.models_registry_path())?,
        ))
    })
}

/// Errors returned by [`LifecycleHandle`] operations.
#[derive(Debug, Error)]
pub enum LifecycleError {
    /// Requested `model_id` is not registered in `models.json`.
    #[error("model not found in registry: {0}")]
    ModelNotFound(String),
    /// Runner spawn or initialization failed.
    #[error("failed to load model '{model_id}': {reason}")]
    LoadFailed {
        /// Target model identifier.
        model_id: String,
        /// Underlying error description.
        reason: String,
    },
    /// The previous runner's process exit has not been confirmed by its supervisor.
    #[error("could not confirm exit of runner '{0}'")]
    ExitUnconfirmed(String),
    /// Configuration reload failed.
    #[error("failed to reload configuration: {0}")]
    ConfigReload(#[from] CoreError),
    /// Lifecycle actor has stopped (daemon shutting down).
    #[error("daemon lifecycle actor is shut down")]
    ActorStopped,
}

/// Request to load (or switch to) a registered model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadRequest {
    /// Registered model identifier in `models.json`.
    pub model_id: String,
    /// When `true`, cancel in-flight requests immediately instead of waiting for drain.
    #[serde(default)]
    pub force: bool,
    /// Optional override for the graceful drain timeout in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_timeout_secs: Option<u64>,
    /// Optional speculative decoding override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_enabled: Option<bool>,
    /// Optional context length override for this load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ctx: Option<usize>,
    /// Optional continuous-batching concurrency override (`1..=8`) for this load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_batch_size: Option<usize>,
    /// Optional Tier-2 idle auto-unload TTL override in seconds (`0` = never auto-unload).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive_secs: Option<u64>,
    /// Optional zero-Host-USM direct-to-NVMe cold KV spilling override for this load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_host_kv: Option<bool>,
    /// Optional `DC-Box` dual-channel sparse KV page selection override for this load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_box: Option<xedeek_core::DcBoxConfig>,
}

/// Request to unload the currently active model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnloadRequest {
    /// When `true`, cancel in-flight requests immediately instead of waiting for drain.
    #[serde(default)]
    pub force: bool,
    /// Optional override for the graceful drain timeout in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_timeout_secs: Option<u64>,
}

/// Progress event streamed as NDJSON during model load/switch operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LifecycleProgressEvent {
    /// Stage identifier: `"draining"`, `"unloading"`, `"spawning"`, `"loading"`, `"ready"`, `"error"`.
    pub stage: String,
    /// Target or active model identifier, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Human-readable status or error message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Model load duration in milliseconds (populated on `"ready"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<f64>,
    /// OS process ID of the isolated runner, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner_pid: Option<u32>,
}

impl LifecycleProgressEvent {
    pub(crate) fn stage(stage: &str, model_id: Option<String>, message: impl Into<String>) -> Self {
        Self {
            stage: stage.into(),
            model_id,
            message: Some(message.into()),
            load_ms: None,
            runner_pid: None,
        }
    }

    /// Creates a `"spawning"` progress event.
    #[must_use]
    pub fn spawning(model_id: impl Into<String>, runner_pid: Option<u32>) -> Self {
        Self {
            stage: "spawning".into(),
            model_id: Some(model_id.into()),
            message: Some("spawning runner".into()),
            load_ms: None,
            runner_pid,
        }
    }

    /// Creates a `"loading"` progress event.
    #[must_use]
    pub fn loading(
        model_id: impl Into<String>,
        message: impl Into<String>,
        runner_pid: Option<u32>,
    ) -> Self {
        Self {
            stage: "loading".into(),
            model_id: Some(model_id.into()),
            message: Some(message.into()),
            load_ms: None,
            runner_pid,
        }
    }

    fn ready(model_id: String, load_ms: f64, runner_pid: Option<u32>) -> Self {
        Self {
            stage: "ready".into(),
            model_id: Some(model_id),
            message: Some("model ready".into()),
            load_ms: Some(load_ms),
            runner_pid,
        }
    }
}

/// Context passed to [`RunnerBackend::spawn_runner`] when starting a model runner.
#[derive(Debug, Clone)]
pub struct RunnerSpawnRequest {
    /// Logical model identifier from `models.json`.
    pub model_id: String,
    /// Resolved model specification (relative paths resolved against `models_dir`).
    pub spec: ModelSpec,
    /// Snapshot of the current daemon configuration.
    pub daemon_cfg: DaemonConfig,
    /// Monotonically increasing session generation counter.
    pub generation: u64,
    /// Cancellation token triggered if the load is aborted.
    pub cancel: CancellationToken,
}

/// Reason a spawned runner process or backend exited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerExit {
    /// OS process exit code if available (`None` for signal termination or in-process runners).
    pub exit_code: Option<i32>,
    /// Human-readable exit or crash description.
    pub message: String,
}

/// Control hooks for an active runner instance (GPU idle residency and shutdown).
#[async_trait]
pub trait RunnerControl: Send + Sync + 'static {
    /// Instructs the runner to enter low-power GPU idle residency (`gt-c0`).
    async fn enter_idle(&self) -> Result<(), InferenceError>;

    /// Instructs the runner to shut down (gracefully when `force` is `false`,
    /// or immediately when `force` is `true`).
    async fn shutdown(&self, force: bool) -> Result<(), InferenceError>;
}

/// Live runner handle returned by [`RunnerBackend::spawn_runner`].
pub struct SpawnedRunner {
    /// OS process ID of the isolated runner child process, if out-of-process.
    pub runner_pid: Option<u32>,
    /// Inference engine handle (local or UDS client).
    pub engine: Arc<dyn InferenceEngine>,
    /// Loaded BPE tokenizer for this model.
    pub tokenizer: Arc<ModelTokenizer>,
    /// Static model and VRAM capacity metadata.
    pub runtime_info: ModelRuntimeInfo,
    /// Effective per-session inference limits.
    pub session_cfg: SessionConfig,
    /// Measured model load duration in milliseconds.
    pub load_ms: f64,
    /// Sent only after the runner exits, including requested shutdown and forced termination.
    /// Dropping the sender without a value indicates loss of supervision.
    pub exit_rx: oneshot::Receiver<RunnerExit>,
    /// Control hooks for idle residency and shutdown.
    pub control: Arc<dyn RunnerControl>,
}

impl std::fmt::Debug for SpawnedRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpawnedRunner")
            .field("runner_pid", &self.runner_pid)
            .field("runtime_info", &self.runtime_info)
            .field("session_cfg", &self.session_cfg)
            .field("load_ms", &self.load_ms)
            .finish_non_exhaustive()
    }
}

/// Seam decoupling the `LifecycleActor` from concrete runner child-process spawning.
#[async_trait]
pub trait RunnerBackend: Send + Sync + 'static {
    /// Spawns and initializes a model runner for `req`, optionally emitting intermediate
    /// progress events (e.g., `"spawning"`, `"loading"`) on `progress_tx`.
    async fn spawn_runner(
        &self,
        req: RunnerSpawnRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError>;

    /// Optional custom [`VisionBackend`] override for a loaded model (defaults to lazy safetensors loading).
    fn vision_backend(&self, _model_id: &str) -> Option<Arc<dyn VisionBackend>> {
        None
    }

    /// Returns `true` if `spec` has a standalone `draft_model` or embedded MTP weights.
    fn has_available_draft(&self, spec: &ModelSpec) -> bool {
        spec.draft_model
            .as_deref()
            .is_some_and(|p| !p.as_os_str().is_empty())
    }
}

/// Result returned by [`LifecycleHandle::reload_config`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReloadConfigResult {
    /// Number of registered models after reload.
    pub models_count: usize,
    /// Reloaded daemon configuration.
    pub daemon: DaemonConfig,
}

enum LifecycleCommand {
    Load {
        req: LoadRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
        reply: oneshot::Sender<Result<DaemonLifecycleSnapshot, LifecycleError>>,
    },
    Unload {
        req: UnloadRequest,
        reply: oneshot::Sender<Result<DaemonLifecycleSnapshot, LifecycleError>>,
    },
    ReloadConfig {
        reply: oneshot::Sender<Result<ReloadConfigResult, LifecycleError>>,
    },
    Snapshot {
        reply: oneshot::Sender<DaemonLifecycleSnapshot>,
    },
}

/// Async handle for sending serialized lifecycle commands to the `LifecycleActor`.
#[derive(Debug, Clone)]
pub struct LifecycleHandle {
    tx: mpsc::Sender<LifecycleCommand>,
}

impl LifecycleHandle {
    async fn call<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<T>) -> LifecycleCommand,
    ) -> Result<T, LifecycleError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(build(reply_tx))
            .await
            .map_err(|_| LifecycleError::ActorStopped)?;
        reply_rx.await.map_err(|_| LifecycleError::ActorStopped)
    }

    /// Loads (or switches to) the model specified by `req`, streaming progress events to `progress_tx`.
    pub async fn load(
        &self,
        req: LoadRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.call(|reply| LifecycleCommand::Load {
            req,
            progress_tx,
            reply,
        })
        .await?
    }

    /// Unloads the currently active model (with immediate cancellation when `force` is `true`).
    pub async fn unload(&self, force: bool) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.unload_with(UnloadRequest {
            force,
            drain_timeout_secs: None,
        })
        .await
    }

    /// Unloads the currently active model with explicit [`UnloadRequest`] options.
    pub async fn unload_with(
        &self,
        req: UnloadRequest,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.call(|reply| LifecycleCommand::Unload { req, reply })
            .await?
    }

    /// Reloads `daemon.json` and `models.json` via the configured [`ConfigLoader`].
    pub async fn reload_config(&self) -> Result<ReloadConfigResult, LifecycleError> {
        self.call(|reply| LifecycleCommand::ReloadConfig { reply })
            .await?
    }

    /// Returns the authoritative current [`DaemonLifecycleSnapshot`] (including live
    /// `keep_alive_remaining_s` when armed).
    pub async fn snapshot(&self) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.call(|reply| LifecycleCommand::Snapshot { reply })
            .await
    }
}

struct LiveRunner {
    model_id: String,
    resolved_spec: ModelSpec,
    requested_spec_override: Option<bool>,
    runner_pid: Option<u32>,
    session: Arc<ModelSession>,
    control: Arc<dyn RunnerControl>,
    exit_rx: oneshot::Receiver<RunnerExit>,
    idle_entered_at: Option<TokioInstant>,
    keep_alive_override: Option<u64>,
    effective_keep_alive_secs: u64,
}

impl LiveRunner {
    fn matches_load_plan(
        &self,
        model_id: &str,
        canonical_spec: &ModelSpec,
        desired_spec: bool,
        desired_ctx: usize,
        desired_batch: usize,
        desired_keep_alive: u64,
    ) -> bool {
        if self.model_id != model_id
            || self.session.max_ctx() != desired_ctx
            || self.session.max_batch_size() != desired_batch
            || self.effective_keep_alive_secs != desired_keep_alive
        {
            return false;
        }
        let mut live_cmp = self.resolved_spec.clone();
        live_cmp.spec_enabled = None;
        let mut req_cmp = canonical_spec.clone();
        req_cmp.spec_enabled = None;
        if live_cmp != req_cmp {
            return false;
        }
        match canonical_spec.spec_enabled {
            Some(explicit) => self.session.runtime_info.dflash2_enabled == explicit,
            None => {
                self.requested_spec_override.is_none()
                    || self.session.runtime_info.dflash2_enabled == desired_spec
            }
        }
    }
}

#[derive(Default)]
enum RunnerSlot {
    #[default]
    Empty,
    Live(Box<LiveRunner>),
    Unconfirmed {
        model_id: String,
        exit_rx: oneshot::Receiver<RunnerExit>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdleAction {
    None,
    EnterIdle,
    AutoUnload,
}

/// Shared state references owned by [`LifecycleActor`].
pub(crate) struct LifecycleActorShared {
    pub(crate) daemon_cfg: Arc<RwLock<DaemonConfig>>,
    pub(crate) models_registry: Arc<RwLock<ModelRegistry>>,
    pub(crate) xdg: XdgPaths,
    pub(crate) metrics: Arc<ServerMetrics>,
    pub(crate) active_session: Arc<RwLock<Option<Arc<ModelSession>>>>,
    pub(crate) activity: Arc<ActivityTracker>,
    pub(crate) shutdown: CancellationToken,
    pub(crate) vision_cache: Arc<VisionEmbeddingCache>,
    pub(crate) vision_coordinator: Arc<VisionEncodeCoordinator>,
}

/// Single-writer actor owning all model lifecycle transitions, unexpected runner crash
/// handling, and the two-tier GPU idle watchdog.
pub(crate) struct LifecycleActor {
    shared: LifecycleActorShared,
    backend: Arc<dyn RunnerBackend>,
    config_loader: ConfigLoader,
    cmd_rx: mpsc::Receiver<LifecycleCommand>,
    generation: u64,
    runner: RunnerSlot,
}

fn phase_snapshot(
    state: DaemonStateKind,
    active_model: Option<String>,
    target_model: Option<String>,
    loading_stage: Option<String>,
    runner_pid: Option<u32>,
) -> DaemonLifecycleSnapshot {
    DaemonLifecycleSnapshot {
        state,
        active_model,
        target_model,
        loading_stage,
        runner_pid,
        gpu_idle: false,
        ..DaemonLifecycleSnapshot::default()
    }
}

impl LifecycleActor {
    pub(crate) fn create(
        shared: LifecycleActorShared,
        backend: Arc<dyn RunnerBackend>,
        config_loader: ConfigLoader,
    ) -> (Self, LifecycleHandle) {
        let (tx, cmd_rx) = mpsc::channel(32);
        shared
            .metrics
            .set_daemon_lifecycle(DaemonLifecycleSnapshot::default());
        let actor = Self {
            shared,
            backend,
            config_loader,
            cmd_rx,
            generation: 0,
            runner: RunnerSlot::Empty,
        };
        (actor, LifecycleHandle { tx })
    }

    fn next_idle_deadline(&self) -> (IdleAction, Option<TokioInstant>) {
        let RunnerSlot::Live(ref live) = self.runner else {
            return (IdleAction::None, None);
        };
        let idle_timeout_secs = read_unpoison(&self.shared.daemon_cfg).idle_timeout_secs;
        let keep_alive_secs = live.effective_keep_alive_secs;
        if live.idle_entered_at.is_none() && idle_timeout_secs > 0 {
            let deadline =
                self.shared.activity.last_activity() + Duration::from_secs(idle_timeout_secs);
            return (IdleAction::EnterIdle, Some(deadline));
        }
        if keep_alive_secs > 0 {
            let base = live
                .idle_entered_at
                .unwrap_or_else(|| self.shared.activity.last_activity());
            return (
                IdleAction::AutoUnload,
                Some(base + Duration::from_secs(keep_alive_secs)),
            );
        }
        (IdleAction::None, None)
    }

    pub(crate) async fn run(mut self) {
        loop {
            let (idle_action, idle_deadline) = self.next_idle_deadline();
            let has_live = matches!(self.runner, RunnerSlot::Live(_));

            tokio::select! {
                biased;

                () = self.shared.shutdown.cancelled() => {
                    self.shutdown_active_runner().await;
                    break;
                }
                maybe_cmd = self.cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        self.shutdown_active_runner().await;
                        break;
                    };
                    self.handle_command(cmd).await;
                }
                exit_res = async {
                    match &mut self.runner {
                        RunnerSlot::Live(live) => (&mut live.exit_rx).await,
                        _ => future::pending().await,
                    }
                }, if has_live => self.handle_unexpected_exit(exit_res),
                () = self.shared.activity.notified(), if has_live => self.handle_activity_wakeup(),
                () = async {
                    match idle_deadline {
                        Some(deadline) => tokio::time::sleep_until(deadline).await,
                        None => future::pending::<()>().await,
                    }
                }, if idle_action != IdleAction::None => self.handle_idle_timeout(idle_action).await,
            }
        }
    }

    async fn handle_command(&mut self, cmd: LifecycleCommand) {
        match cmd {
            LifecycleCommand::Load {
                req,
                progress_tx,
                reply,
            } => {
                let _ = reply.send(self.handle_load(req, &progress_tx).await);
            }
            LifecycleCommand::Unload { req, reply } => {
                let _ = reply.send(self.handle_unload(req, None).await);
            }
            LifecycleCommand::ReloadConfig { reply } => {
                let _ = reply.send(self.handle_reload_config());
            }
            LifecycleCommand::Snapshot { reply } => {
                let _ = reply.send(self.shared.metrics.daemon_lifecycle());
            }
        }
    }

    fn ready_snapshot(
        model_id: String,
        runner_pid: Option<u32>,
        gpu_idle: bool,
        keep_alive_remaining_s: Option<u64>,
    ) -> DaemonLifecycleSnapshot {
        DaemonLifecycleSnapshot {
            state: DaemonStateKind::Ready,
            active_model: Some(model_id),
            runner_pid,
            gpu_idle,
            keep_alive_remaining_s,
            ..DaemonLifecycleSnapshot::default()
        }
    }

    fn failed_snapshot(model_id: String, reason: String) -> DaemonLifecycleSnapshot {
        DaemonLifecycleSnapshot {
            state: DaemonStateKind::Failed,
            target_model: Some(model_id),
            gpu_idle: true,
            last_error: Some(reason),
            ..DaemonLifecycleSnapshot::default()
        }
    }

    async fn fail_load(
        progress_tx: &mpsc::Sender<LifecycleProgressEvent>,
        model_id: String,
        reason: String,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        let _ = progress_tx
            .send(LifecycleProgressEvent::stage(
                "error",
                Some(model_id.clone()),
                reason.clone(),
            ))
            .await;
        Err(LifecycleError::LoadFailed { model_id, reason })
    }

    fn handle_activity_wakeup(&mut self) {
        let RunnerSlot::Live(ref mut live) = self.runner else {
            return;
        };
        if live.idle_entered_at.take().is_some() {
            let snap = Self::ready_snapshot(live.model_id.clone(), live.runner_pid, false, None);
            self.shared.metrics.set_daemon_lifecycle(snap);
        }
    }

    async fn handle_idle_timeout(&mut self, action: IdleAction) {
        let RunnerSlot::Live(live) = &mut self.runner else {
            return;
        };
        let is_idle_now = self.shared.metrics.active_requests() == 0
            && self.shared.metrics.queued_requests() == 0
            && live.session.available_slots() == live.session.max_batch_size();
        if !is_idle_now {
            self.shared.activity.mark_activity();
            return;
        }

        match action {
            IdleAction::None => {}
            IdleAction::EnterIdle => {
                // Hold every slot while entering idle residency to exclude concurrent requests.
                let Some(permit) = live.session.try_acquire_all_slots() else {
                    self.shared.activity.mark_activity();
                    return;
                };
                let result =
                    tokio::time::timeout(RUNNER_CONTROL_TIMEOUT, live.control.enter_idle()).await;
                drop(permit);
                if !matches!(result, Ok(Ok(()))) {
                    tracing::warn!(model = %live.model_id, ?result, "runner enter_idle failed");
                    self.shared.activity.mark_activity();
                    return;
                }
                live.idle_entered_at = Some(TokioInstant::now());
                let keep_alive_secs = live.effective_keep_alive_secs;
                let snap = Self::ready_snapshot(
                    live.model_id.clone(),
                    live.runner_pid,
                    true,
                    (keep_alive_secs > 0).then_some(keep_alive_secs),
                );
                self.shared.metrics.set_daemon_lifecycle(snap);
            }
            IdleAction::AutoUnload => {
                tracing::info!("Tier-2 keep_alive_secs expired; auto-unloading active model");
                let _ = self.handle_unload(UnloadRequest::default(), None).await;
            }
        }
    }

    fn handle_unexpected_exit(&mut self, exit_res: Result<RunnerExit, oneshot::error::RecvError>) {
        let RunnerSlot::Live(live) = std::mem::take(&mut self.runner) else {
            return;
        };
        let reason = match exit_res {
            Ok(RunnerExit {
                exit_code: Some(code),
                message,
            }) => format!(
                "runner for '{}' exited unexpectedly (code {code}): {message}",
                live.model_id
            ),
            Ok(RunnerExit {
                exit_code: None,
                message,
            }) => format!(
                "runner for '{}' exited unexpectedly: {message}",
                live.model_id
            ),
            Err(_) => {
                self.runner = RunnerSlot::Unconfirmed {
                    model_id: live.model_id.clone(),
                    exit_rx: live.exit_rx,
                };
                LifecycleError::ExitUnconfirmed(live.model_id.clone()).to_string()
            }
        };
        tracing::error!(model = %live.model_id, reason = %reason, "unexpected runner exit");
        live.session.cancel();
        *write_unpoison(&self.shared.active_session) = None;
        self.shared.metrics.on_session_stopped();
        self.shared
            .metrics
            .set_daemon_lifecycle(Self::failed_snapshot(live.model_id, reason));
    }

    async fn shutdown_active_runner(&mut self) {
        if let RunnerSlot::Live(live) = std::mem::take(&mut self.runner) {
            live.session.cancel();
            if self.stop_runner(live, false).await.is_ok() {
                self.shared
                    .metrics
                    .set_daemon_lifecycle(DaemonLifecycleSnapshot::default());
            }
        }
    }

    async fn stop_runner(
        &mut self,
        mut live: Box<LiveRunner>,
        mut force: bool,
    ) -> Result<(), LifecycleError> {
        *write_unpoison(&self.shared.active_session) = None;
        self.shared.metrics.on_session_stopped();
        loop {
            let result = async {
                let signal = live.control.shutdown(force);
                if let Err(err) = tokio::time::timeout(RUNNER_CONTROL_TIMEOUT, signal).await? {
                    tracing::warn!(model = %live.model_id, error = %err, "runner shutdown returned error");
                }
                // Only the supervisor can confirm that the old process has exited.
                tokio::time::timeout(RUNNER_EXIT_TIMEOUT, &mut live.exit_rx).await
            }
            .await;
            match result {
                Ok(Ok(_)) => return Ok(()),
                Err(_) if !force => {
                    tracing::warn!(model = %live.model_id, "runner shutdown timed out, forcing exit");
                    force = true;
                }
                _ => {
                    let err = LifecycleError::ExitUnconfirmed(live.model_id.clone());
                    tracing::error!(error = %err, "blocking model loads until runner exit is confirmed");
                    self.shared
                        .metrics
                        .set_daemon_lifecycle(Self::failed_snapshot(
                            live.model_id.clone(),
                            err.to_string(),
                        ));
                    self.runner = RunnerSlot::Unconfirmed {
                        model_id: live.model_id,
                        exit_rx: live.exit_rx,
                    };
                    return Err(err);
                }
            }
        }
    }

    async fn drain_and_unload_live(
        &mut self,
        force: bool,
        drain_timeout_override: Option<u64>,
        target_model: Option<String>,
        progress_tx: Option<&mpsc::Sender<LifecycleProgressEvent>>,
    ) -> Result<(), LifecycleError> {
        if let RunnerSlot::Unconfirmed { model_id, exit_rx } = &mut self.runner {
            // A delayed wait() result permits a later retry. A closed channel never does.
            exit_rx
                .try_recv()
                .map_err(|_| LifecycleError::ExitUnconfirmed(model_id.clone()))?;
        }
        let RunnerSlot::Live(live) = std::mem::take(&mut self.runner) else {
            return Ok(());
        };
        let drain_secs = drain_timeout_override
            .unwrap_or_else(|| read_unpoison(&self.shared.daemon_cfg).drain_timeout_secs);

        self.shared.metrics.set_daemon_lifecycle(phase_snapshot(
            DaemonStateKind::Draining,
            Some(live.model_id.clone()),
            target_model.clone(),
            Some("draining".into()),
            live.runner_pid,
        ));
        if let Some(tx) = progress_tx {
            let verb = if force {
                "force-cancelling"
            } else {
                "draining"
            };
            let _ = tx
                .send(LifecycleProgressEvent::stage(
                    "draining",
                    Some(live.model_id.clone()),
                    format!("{verb} in-flight requests for '{}'", live.model_id),
                ))
                .await;
        }

        let effective_force = live.session.drain_active_slots(force, drain_secs).await;

        self.shared.metrics.set_daemon_lifecycle(phase_snapshot(
            DaemonStateKind::Unloading,
            Some(live.model_id.clone()),
            target_model,
            Some("unloading".into()),
            live.runner_pid,
        ));
        if let Some(tx) = progress_tx {
            let _ = tx
                .send(LifecycleProgressEvent::stage(
                    "unloading",
                    Some(live.model_id.clone()),
                    format!("unloading '{}'", live.model_id),
                ))
                .await;
        }

        self.stop_runner(live, effective_force).await
    }

    async fn handle_unload(
        &mut self,
        req: UnloadRequest,
        progress_tx: Option<&mpsc::Sender<LifecycleProgressEvent>>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.drain_and_unload_live(req.force, req.drain_timeout_secs, None, progress_tx)
            .await?;
        let snap = DaemonLifecycleSnapshot::default();
        self.shared.metrics.set_daemon_lifecycle(snap.clone());
        Ok(snap)
    }

    async fn resolve_load_plan(
        &self,
        req: &LoadRequest,
        progress_tx: &mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<(DaemonConfig, ModelSpec, ModelSpec, bool, usize, usize, u64), LifecycleError> {
        let lookup = {
            let cfg = read_unpoison(&self.shared.daemon_cfg).clone();
            let models_dir = cfg.effective_models_dir(&self.shared.xdg);
            let reg = read_unpoison(&self.shared.models_registry);
            reg.get(&req.model_id)
                .map(|spec| (cfg.clone(), spec.resolve_paths(&models_dir)))
        };
        let Some((daemon_cfg, mut resolved_spec)) = lookup else {
            let err = LifecycleError::ModelNotFound(req.model_id.clone());
            let _ = progress_tx
                .send(LifecycleProgressEvent::stage(
                    "error",
                    Some(req.model_id.clone()),
                    err.to_string(),
                ))
                .await;
            return Err(err);
        };

        let has_available_draft = self.backend.has_available_draft(&resolved_spec);
        if let Err(reason) =
            apply_load_overrides(req, &daemon_cfg, &mut resolved_spec, has_available_draft)
        {
            return Self::fail_load(progress_tx, req.model_id.clone(), reason)
                .await
                .map(|_| unreachable!());
        }
        let effective_spec_override = resolved_spec.spec_enabled;
        let desired_spec = resolved_spec.speculation_enabled(has_available_draft);
        let desired_ctx = resolved_spec.max_ctx.unwrap_or(4096);
        let desired_batch = resolved_spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, 8);
        let desired_keep_alive = daemon_cfg.effective_keep_alive_secs(req.keep_alive_secs);

        let mut canonical_spec = resolved_spec.clone();
        canonical_spec.spec_enabled = effective_spec_override;
        canonical_spec.max_ctx = Some(desired_ctx);
        canonical_spec.max_batch_size = Some(desired_batch);
        canonical_spec.zero_host_kv = Some(
            resolved_spec
                .zero_host_kv
                .unwrap_or(daemon_cfg.zero_host_kv),
        );
        canonical_spec.dc_box = resolved_spec.dc_box.or(daemon_cfg.dc_box);

        Ok((
            daemon_cfg,
            resolved_spec,
            canonical_spec,
            desired_spec,
            desired_ctx,
            desired_batch,
            desired_keep_alive,
        ))
    }

    async fn install_spawned_runner(
        &mut self,
        req: LoadRequest,
        spawned: SpawnedRunner,
        mut canonical_spec: ModelSpec,
        vision_model_path: Option<std::path::PathBuf>,
        desired_keep_alive: u64,
        progress_tx: &mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        let requested_spec_override = canonical_spec.spec_enabled;
        // Reflect the runner's actual post-roofline-gate speculation state in canonical_spec.
        canonical_spec.spec_enabled = Some(spawned.runtime_info.dflash2_enabled);
        let mut session_builder = ModelSession::new(
            self.generation,
            req.model_id.clone(),
            spawned.session_cfg,
            Arc::clone(&spawned.engine),
            spawned.tokenizer,
            self.shared.shutdown.child_token(),
            spawned.runtime_info.clone(),
        )
        .with_vision_coordinator(Arc::clone(&self.shared.vision_coordinator))
        .with_vision_model_path(vision_model_path)
        .with_vision_cache(Arc::clone(&self.shared.vision_cache));
        if let Some(custom_vision) = self.backend.vision_backend(&req.model_id) {
            session_builder = session_builder.with_vision_backend(custom_vision);
        }
        let session = Arc::new(session_builder);
        let prewarm_engine = Arc::clone(&spawned.engine);
        let prewarm_probe: Arc<dyn Fn() -> bool + Send + Sync> =
            Arc::new(move || prewarm_engine.is_prewarm_complete());

        let kv_cap_tokens = session.kv_cache_capacity_tokens();
        *write_unpoison(&self.shared.active_session) = Some(Arc::clone(&session));
        self.shared.metrics.on_session_started(
            spawned.runtime_info,
            spawned.runner_pid,
            Some(prewarm_probe),
        );
        self.shared
            .metrics
            .set_kv_cache_capacity_tokens(kv_cap_tokens);
        self.shared.activity.mark_activity();

        self.runner = RunnerSlot::Live(Box::new(LiveRunner {
            model_id: req.model_id.clone(),
            resolved_spec: canonical_spec,
            requested_spec_override,
            runner_pid: spawned.runner_pid,
            session,
            control: spawned.control,
            exit_rx: spawned.exit_rx,
            idle_entered_at: None,
            keep_alive_override: req.keep_alive_secs,
            effective_keep_alive_secs: desired_keep_alive,
        }));

        let snap = Self::ready_snapshot(req.model_id.clone(), spawned.runner_pid, false, None);
        self.shared.metrics.set_daemon_lifecycle(snap.clone());
        let _ = progress_tx
            .send(LifecycleProgressEvent::ready(
                req.model_id,
                spawned.load_ms,
                spawned.runner_pid,
            ))
            .await;
        Ok(snap)
    }

    async fn spawn_runner_with_progress(
        &self,
        spawn_req: RunnerSpawnRequest,
        progress_tx: &mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        let (backend_tx, mut backend_rx) = mpsc::channel::<LifecycleProgressEvent>(16);
        let (fwd_metrics, fwd_model_id, fwd_caller) = (
            Arc::clone(&self.shared.metrics),
            spawn_req.model_id.clone(),
            progress_tx.clone(),
        );
        let forwarder = tokio::spawn(async move {
            while let Some(ev) = backend_rx.recv().await {
                fwd_metrics.set_daemon_lifecycle(phase_snapshot(
                    DaemonStateKind::Loading,
                    None,
                    Some(fwd_model_id.clone()),
                    Some(ev.stage.clone()),
                    ev.runner_pid,
                ));
                let _ = fwd_caller.send(ev).await;
            }
        });
        let spawn_res = self.backend.spawn_runner(spawn_req, backend_tx).await;
        let _ = forwarder.await;
        spawn_res
    }

    async fn handle_load(
        &mut self,
        req: LoadRequest,
        progress_tx: &mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        let (
            daemon_cfg,
            resolved_spec,
            canonical_spec,
            desired_spec,
            desired_ctx,
            desired_batch,
            desired_keep_alive,
        ) = self.resolve_load_plan(&req, progress_tx).await?;

        if !req.force {
            if let RunnerSlot::Live(ref live) = self.runner {
                if live.matches_load_plan(
                    &req.model_id,
                    &canonical_spec,
                    desired_spec,
                    desired_ctx,
                    desired_batch,
                    desired_keep_alive,
                ) {
                    let _ = progress_tx
                        .send(LifecycleProgressEvent::ready(
                            live.model_id.clone(),
                            0.0,
                            live.runner_pid,
                        ))
                        .await;
                    return Ok(self.shared.metrics.daemon_lifecycle());
                }
            }
        }

        if let Err(err) = self
            .drain_and_unload_live(
                req.force,
                req.drain_timeout_secs,
                Some(req.model_id.clone()),
                Some(progress_tx),
            )
            .await
        {
            return Self::fail_load(progress_tx, req.model_id, err.to_string()).await;
        }

        self.generation += 1;
        let generation = self.generation;
        self.shared.metrics.set_daemon_lifecycle(phase_snapshot(
            DaemonStateKind::Loading,
            None,
            Some(req.model_id.clone()),
            Some("spawning".into()),
            None,
        ));
        let _ = progress_tx
            .send(LifecycleProgressEvent::spawning(req.model_id.clone(), None))
            .await;

        let vision_model_path =
            xedeek_frontend::vision::CpuVisionEncoder::dir_has_vision_weights(&resolved_spec.model)
                .then(|| resolved_spec.model.clone());
        let spawn_req = RunnerSpawnRequest {
            model_id: req.model_id.clone(),
            spec: resolved_spec,
            daemon_cfg,
            generation,
            cancel: self.shared.shutdown.child_token(),
        };

        match self
            .spawn_runner_with_progress(spawn_req, progress_tx)
            .await
        {
            Ok(spawned) => {
                self.install_spawned_runner(
                    req,
                    spawned,
                    canonical_spec,
                    vision_model_path,
                    desired_keep_alive,
                    progress_tx,
                )
                .await
            }
            Err(err) => {
                let reason = err.to_string();
                *write_unpoison(&self.shared.active_session) = None;
                self.shared.metrics.on_session_stopped();
                self.shared
                    .metrics
                    .set_daemon_lifecycle(Self::failed_snapshot(
                        req.model_id.clone(),
                        reason.clone(),
                    ));
                Self::fail_load(progress_tx, req.model_id, reason).await
            }
        }
    }

    fn handle_reload_config(&mut self) -> Result<ReloadConfigResult, LifecycleError> {
        let (new_cfg, new_registry) = (self.config_loader)()?;
        new_cfg.validate()?;
        new_registry.validate()?;

        let models_count = new_registry.len();
        *write_unpoison(&self.shared.daemon_cfg) = new_cfg.clone();
        *write_unpoison(&self.shared.models_registry) = new_registry;
        if let RunnerSlot::Live(live) = &mut self.runner {
            let ttl = new_cfg.effective_keep_alive_secs(live.keep_alive_override);
            live.effective_keep_alive_secs = ttl;
            if let Some(since) = live.idle_entered_at {
                let mut snap = self.shared.metrics.daemon_lifecycle();
                snap.keep_alive_remaining_s =
                    (ttl > 0).then(|| ttl.saturating_sub(since.elapsed().as_secs()));
                self.shared.metrics.set_daemon_lifecycle(snap);
            }
        }
        Ok(ReloadConfigResult {
            models_count,
            daemon: new_cfg,
        })
    }
}

/// Loaded CPU-only embedding model session registered on [`DaemonState`] for `POST /v1/embeddings`.
pub struct EmbeddingSession {
    /// Canonical model identifier returned in `/v1/embeddings` and `/v1/models`.
    pub model_id: String,
    /// Optional additional routing aliases (e.g. original CLI path or short name).
    aliases: Vec<String>,
    /// Underlying async [`EmbeddingEngine`] (`0 B` GPU VRAM).
    engine: Arc<dyn EmbeddingEngine>,
    /// Checkpoint tokenizer used to encode string inputs into token IDs.
    tokenizer: Arc<ModelTokenizer>,
    /// Cached static model metadata (`hidden_size`, `max_ctx`, `vram_used_bytes`).
    pub info: EmbeddingModelInfo,
}

impl std::fmt::Debug for EmbeddingSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingSession")
            .field("model_id", &self.model_id)
            .field("aliases", &self.aliases)
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl EmbeddingSession {
    /// Creates an [`EmbeddingSession`] from a loaded [`EmbeddingEngine`] and [`ModelTokenizer`].
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        engine: Arc<dyn EmbeddingEngine>,
        tokenizer: Arc<ModelTokenizer>,
    ) -> Self {
        let model_id = model_id.into();
        let mut info = engine.info();
        if info.model_id.is_empty() {
            info.model_id.clone_from(&model_id);
        }
        Self {
            model_id,
            aliases: Vec::new(),
            engine,
            tokenizer,
            info,
        }
    }

    /// Appends additional routing aliases (ignoring blanks and duplicates).
    #[must_use]
    pub fn with_aliases(mut self, aliases: impl IntoIterator<Item = String>) -> Self {
        for alias in aliases {
            let trimmed = alias.trim();
            if !trimmed.is_empty()
                && trimmed != self.model_id
                && !self.aliases.iter().any(|a| a == trimmed)
            {
                self.aliases.push(trimmed.to_owned());
            }
        }
        self
    }

    /// Returns `true` when `name` matches [`Self::model_id`] or any configured alias.
    #[must_use]
    pub fn matches_name(&self, name: &str) -> bool {
        self.model_id == name || self.aliases.iter().any(|a| a == name)
    }

    /// Returns the vocabulary size of the session's bound tokenizer.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Encodes a batch of UTF-8 input strings into token-ID sequences on a blocking thread.
    pub(crate) async fn encode_texts(
        &self,
        texts: Vec<String>,
    ) -> Result<Vec<Vec<i32>>, (axum::http::StatusCode, &'static str, String)> {
        let tok = Arc::clone(&self.tokenizer);
        tokio::task::spawn_blocking(move || {
            let mut batches = Vec::with_capacity(texts.len());
            for (idx, text) in texts.iter().enumerate() {
                let ids = tok.encode_with_special_tokens(text).map_err(|e| {
                    (
                        axum::http::StatusCode::BAD_REQUEST,
                        "tokenization_error",
                        format!("Tokenization error at input index {idx}: {e}"),
                    )
                })?;
                if ids.is_empty() {
                    return Err((
                        axum::http::StatusCode::BAD_REQUEST,
                        "empty_input",
                        format!("`input` at index {idx} produced zero tokens"),
                    ));
                }
                batches.push(ids);
            }
            Ok(batches)
        })
        .await
        .map_err(|e| {
            tracing::error!(error = %e, "embedding tokenization task panicked");
            (
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "tokenization_error",
                "Internal tokenization error".to_owned(),
            )
        })?
    }

    /// Executes an embedding request against this session's underlying [`EmbeddingEngine`].
    pub async fn embed(
        &self,
        req: crate::engine_trait::EmbeddingRequest,
    ) -> Result<crate::engine_trait::EmbeddingResponse, InferenceError> {
        self.engine.embed(req).await
    }
}

/// Long-lived daemon state shared across the TCP data-plane router, the UDS
/// control-plane router, and the background `LifecycleActor`.
pub struct DaemonState {
    daemon_cfg: Arc<RwLock<DaemonConfig>>,
    models_registry: Arc<RwLock<ModelRegistry>>,
    session_logger: Arc<SessionLogger>,
    metrics: Arc<ServerMetrics>,
    active_session: Arc<RwLock<Option<Arc<ModelSession>>>>,
    embedding_models: Arc<RwLock<BTreeMap<String, Arc<EmbeddingSession>>>>,
    lifecycle: Arc<LifecycleHandle>,
    shutdown: CancellationToken,
    activity: Arc<ActivityTracker>,
    vision_cache: Arc<VisionEmbeddingCache>,
    vision_coordinator: Arc<VisionEncodeCoordinator>,
}

impl std::fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonState")
            .field("lifecycle_snapshot", &self.metrics.daemon_lifecycle())
            .field("shutdown", &self.shutdown.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl DaemonState {
    /// Starts a new [`DaemonState`] with default [`XdgPaths::from_env`] and spawns its `LifecycleActor`.
    #[must_use]
    pub fn start(
        daemon_cfg: DaemonConfig,
        models_registry: ModelRegistry,
        backend: Arc<dyn RunnerBackend>,
        config_loader: ConfigLoader,
    ) -> (Arc<Self>, JoinHandle<()>) {
        Self::start_with_xdg(
            daemon_cfg,
            models_registry,
            XdgPaths::from_env(),
            backend,
            config_loader,
        )
    }

    /// Starts a new [`DaemonState`] bound to explicit [`XdgPaths`] and spawns its `LifecycleActor`.
    #[must_use]
    pub fn start_with_xdg(
        daemon_cfg: DaemonConfig,
        models_registry: ModelRegistry,
        xdg: XdgPaths,
        backend: Arc<dyn RunnerBackend>,
        config_loader: ConfigLoader,
    ) -> (Arc<Self>, JoinHandle<()>) {
        let (log_dir, max_bytes) = daemon_cfg.session_log_settings();
        let session_logger = Arc::new(SessionLogger::new(&log_dir, max_bytes));
        let status_logger = Arc::clone(&session_logger);
        let metrics = Arc::new(ServerMetrics::with_status_provider(
            ModelRuntimeInfo::default(),
            TelemetryProbePaths::host_only(),
            move || RuntimeStatus {
                prewarm_complete: true,
                session_log_dropped: status_logger.dropped_count(),
            },
        ));
        let moe_cpu_threads = daemon_cfg.moe_cpu_threads;
        let daemon_cfg = Arc::new(RwLock::new(daemon_cfg));
        let models_registry = Arc::new(RwLock::new(models_registry));
        let active_session = Arc::new(RwLock::new(None));
        let shutdown = CancellationToken::new();
        let activity = Arc::new(ActivityTracker::new());
        let vision_cache = Arc::new(VisionEmbeddingCache::default());
        let vision_coordinator = Arc::new(VisionEncodeCoordinator::for_host(moe_cpu_threads));

        let (actor, handle) = LifecycleActor::create(
            LifecycleActorShared {
                daemon_cfg: Arc::clone(&daemon_cfg),
                models_registry: Arc::clone(&models_registry),
                xdg,
                metrics: Arc::clone(&metrics),
                active_session: Arc::clone(&active_session),
                activity: Arc::clone(&activity),
                shutdown: shutdown.clone(),
                vision_cache: Arc::clone(&vision_cache),
                vision_coordinator: Arc::clone(&vision_coordinator),
            },
            backend,
            config_loader,
        );
        let actor_task = tokio::spawn(actor.run());
        let state = Arc::new(Self {
            daemon_cfg,
            models_registry,
            session_logger,
            metrics,
            active_session,
            embedding_models: Arc::new(RwLock::new(BTreeMap::new())),
            lifecycle: Arc::new(handle),
            shutdown,
            activity,
            vision_cache,
            vision_coordinator,
        });
        (state, actor_task)
    }

    /// Returns a clone of the current [`DaemonConfig`].
    #[must_use]
    pub fn daemon_cfg(&self) -> DaemonConfig {
        read_unpoison(&self.daemon_cfg).clone()
    }

    /// Returns a clone of the current [`ModelRegistry`].
    #[must_use]
    pub fn models_registry(&self) -> ModelRegistry {
        read_unpoison(&self.models_registry).clone()
    }

    /// Returns the shared [`SessionLogger`].
    #[must_use]
    pub fn session_logger(&self) -> &Arc<SessionLogger> {
        &self.session_logger
    }

    /// Returns the process-local bounded LRU [`VisionEmbeddingCache`] retained across model switches.
    #[must_use]
    pub fn vision_cache(&self) -> &Arc<VisionEmbeddingCache> {
        &self.vision_cache
    }

    /// Returns the process-local core-isolated [`VisionEncodeCoordinator`].
    #[must_use]
    pub fn vision_coordinator(&self) -> &Arc<VisionEncodeCoordinator> {
        &self.vision_coordinator
    }

    pub(crate) fn services(&self) -> DaemonServices {
        DaemonServices {
            metrics: Arc::clone(&self.metrics),
            session_logger: Arc::clone(&self.session_logger),
            activity: Arc::clone(&self.activity),
        }
    }

    /// Unloads the active model via the lifecycle actor.
    pub async fn unload_model(
        &self,
        req: UnloadRequest,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.lifecycle.unload_with(req).await
    }

    /// Reloads daemon and model registry configuration via the lifecycle actor.
    pub async fn reload_config(&self) -> Result<ReloadConfigResult, LifecycleError> {
        self.lifecycle.reload_config().await
    }

    /// Returns the count of currently active in-flight inference requests.
    #[must_use]
    pub fn active_requests(&self) -> i64 {
        self.metrics.active_requests()
    }

    /// Returns the count of currently queued inference requests.
    #[must_use]
    pub fn queued_requests(&self) -> i64 {
        self.metrics.queued_requests()
    }

    /// Returns the currently active [`ModelSession`], if a model is loaded.
    #[must_use]
    pub fn active_session(&self) -> Option<Arc<ModelSession>> {
        read_unpoison(&self.active_session).clone()
    }

    /// Registers (or replaces) a CPU-only [`EmbeddingSession`] for `POST /v1/embeddings`.
    pub fn register_embedding_model(&self, session: Arc<EmbeddingSession>) {
        write_unpoison(&self.embedding_models).insert(session.model_id.clone(), session);
    }

    /// Unregisters an [`EmbeddingSession`] by canonical `model_id`, returning it if present.
    pub fn unregister_embedding_model(&self, model_id: &str) -> Option<Arc<EmbeddingSession>> {
        write_unpoison(&self.embedding_models).remove(model_id)
    }

    /// Resolves a loaded [`EmbeddingSession`] by exact `model_id` or alias.
    #[must_use]
    pub fn embedding_session(&self, model: &str) -> Option<Arc<EmbeddingSession>> {
        let guard = read_unpoison(&self.embedding_models);
        if let Some(exact) = guard.get(model) {
            return Some(Arc::clone(exact));
        }
        guard.values().find(|s| s.matches_name(model)).cloned()
    }

    /// Returns all registered [`EmbeddingSession`]s in deterministic `model_id` order.
    #[must_use]
    pub fn list_embedding_models(&self) -> Vec<Arc<EmbeddingSession>> {
        read_unpoison(&self.embedding_models)
            .values()
            .cloned()
            .collect()
    }

    /// Returns the [`LifecycleHandle`] for sending serialized lifecycle commands.
    #[must_use]
    pub fn lifecycle(&self) -> &Arc<LifecycleHandle> {
        &self.lifecycle
    }

    /// Returns the current [`DaemonLifecycleSnapshot`] from [`ServerMetrics`].
    #[must_use]
    pub fn lifecycle_snapshot(&self) -> DaemonLifecycleSnapshot {
        self.metrics.daemon_lifecycle()
    }

    /// Queries the live lifecycle actor for an authoritative snapshot, falling back to cached
    /// telemetry if the actor has stopped.
    pub async fn live_lifecycle_snapshot(&self) -> DaemonLifecycleSnapshot {
        self.lifecycle
            .snapshot()
            .await
            .unwrap_or_else(|_| self.lifecycle_snapshot())
    }

    /// Loads a model via the lifecycle actor, streaming progress events over `progress_tx`.
    pub async fn load_model(
        &self,
        req: LoadRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.lifecycle.load(req, progress_tx).await
    }

    /// Spawns a background model load on the lifecycle actor and returns its NDJSON progress stream.
    #[must_use]
    pub fn spawn_load_model(&self, req: LoadRequest) -> mpsc::Receiver<LifecycleProgressEvent> {
        let (progress_tx, progress_rx) = mpsc::channel::<LifecycleProgressEvent>(32);
        let lifecycle = Arc::clone(&self.lifecycle);
        tokio::spawn(async move {
            let model_id = req.model_id.clone();
            if let Err(LifecycleError::ActorStopped) =
                lifecycle.load(req, progress_tx.clone()).await
            {
                let _ = progress_tx
                    .send(LifecycleProgressEvent::stage(
                        "error",
                        Some(model_id),
                        LifecycleError::ActorStopped.to_string(),
                    ))
                    .await;
            }
        });
        progress_rx
    }

    /// Triggers graceful daemon shutdown (stops HTTP/UDS listeners and the lifecycle actor).
    pub fn trigger_shutdown(&self) {
        self.shutdown.cancel();
    }

    /// Resolves once daemon shutdown has been triggered.
    pub async fn wait_for_shutdown(&self) {
        self.shutdown.cancelled().await;
    }

    /// Returns `true` if daemon shutdown has been triggered.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.is_cancelled()
    }

    pub(crate) async fn render_prometheus(&self) -> Result<String, tokio::task::JoinError> {
        let metrics = Arc::clone(&self.metrics);
        tokio::task::spawn_blocking(move || metrics.render_prometheus()).await
    }

    pub(crate) async fn render_metrics_json(
        &self,
    ) -> Result<serde_json::Value, tokio::task::JoinError> {
        let metrics = Arc::clone(&self.metrics);
        tokio::task::spawn_blocking(move || metrics.render_json()).await
    }
}

fn apply_load_overrides(
    req: &LoadRequest,
    daemon_cfg: &DaemonConfig,
    resolved_spec: &mut ModelSpec,
    has_available_draft: bool,
) -> Result<(), String> {
    resolved_spec.zero_host_kv = req.zero_host_kv.or(resolved_spec.zero_host_kv);
    resolved_spec.dc_box = req.dc_box.or(resolved_spec.dc_box);
    if let Some(dc_box) = resolved_spec.dc_box.or(daemon_cfg.dc_box) {
        dc_box.validate().map_err(|err| err.to_string())?;
    }
    if resolved_spec
        .zero_host_kv
        .unwrap_or(daemon_cfg.zero_host_kv)
        && daemon_cfg.kv_cache_disk_gb <= 0.0
    {
        return Err("zero_host_kv requires NVMe cache enabled (kv_cache_disk_gb > 0)".into());
    }
    if let Some(ctx) = req.max_ctx {
        if ctx == 0 {
            return Err("max_ctx must be >= 1".into());
        }
        resolved_spec.max_ctx = Some(ctx);
    }
    if let Some(bs) = req.max_batch_size {
        if bs == 0 || bs > 8 {
            return Err("max_batch_size must be in 1..=8".into());
        }
        resolved_spec.max_batch_size = Some(bs);
    }
    let effective_spec_override = req.spec_enabled.or(resolved_spec.spec_enabled);
    if effective_spec_override == Some(true) && !has_available_draft {
        return Err(format!(
            "speculative decoding requested for '{}', but no `draft_model` or embedded MTP weights are present",
            req.model_id
        ));
    }
    resolved_spec.spec_enabled = effective_spec_override;
    Ok(())
}
