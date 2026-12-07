//! Single-writer `LifecycleActor` state machine, [`RunnerBackend`] seam,
//! progress streaming events, and two-tier GPU idle watchdog.

use std::future;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant as TokioInstant;
use tokio_util::sync::CancellationToken;
use xedeek_core::{CoreError, DaemonConfig, ModelRegistry, ModelSpec, XdgPaths};
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_runtime::telemetry::{
    DaemonLifecycleSnapshot, DaemonStateKind, ModelRuntimeInfo, ServerMetrics,
};

use crate::engine_trait::{InferenceEngine, InferenceError};
use crate::session::{ActivityTracker, ModelSession, SessionConfig};
use crate::{read_unpoison, write_unpoison};

/// Closure returning freshly loaded `(DaemonConfig, ModelRegistry)` on `reload-config`.
pub type ConfigLoader =
    Arc<dyn Fn() -> Result<(DaemonConfig, ModelRegistry), CoreError> + Send + Sync>;

/// Creates a [`ConfigLoader`] reading `daemon.json` and `models.json` from `xdg`.
#[must_use]
pub fn xdg_config_loader(xdg: XdgPaths) -> ConfigLoader {
    Arc::new(move || {
        let daemon_cfg = DaemonConfig::load_or_default(xdg.daemon_config_path())?;
        let registry = ModelRegistry::load_or_empty(xdg.models_registry_path())?;
        Ok((daemon_cfg, registry))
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
    /// Optional speculative decoding override (`None` = honor `ModelSpec.spec_enabled` or default
    /// to `true` when `draft_model` is configured; `Some(false)` = disable; `Some(true)` = require `draft_model`).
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
    /// Creates a `"draining"` progress event.
    #[must_use]
    pub fn draining(model_id: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            stage: "draining".into(),
            model_id: Some(model_id.into()),
            message: Some(message.into()),
            load_ms: None,
            runner_pid: None,
        }
    }

    /// Creates an `"unloading"` progress event.
    #[must_use]
    pub fn unloading(model_id: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            stage: "unloading".into(),
            model_id: Some(model_id.into()),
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

    /// Creates a `"ready"` progress event.
    #[must_use]
    pub fn ready(model_id: impl Into<String>, load_ms: f64, runner_pid: Option<u32>) -> Self {
        Self {
            stage: "ready".into(),
            model_id: Some(model_id.into()),
            message: Some("model ready".into()),
            load_ms: Some(load_ms),
            runner_pid,
        }
    }

    /// Creates an `"error"` progress event.
    #[must_use]
    pub fn error(model_id: Option<String>, message: impl Into<String>) -> Self {
        Self {
            stage: "error".into(),
            model_id,
            message: Some(message.into()),
            load_ms: None,
            runner_pid: None,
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
    pub tokenizer: Arc<BpeTokenizer>,
    /// Static model and VRAM capacity metadata.
    pub runtime_info: ModelRuntimeInfo,
    /// Effective per-session inference limits.
    pub session_cfg: SessionConfig,
    /// Measured model load duration in milliseconds.
    pub load_ms: f64,
    /// Oneshot channel resolving if the runner exits unexpectedly.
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

impl SpawnedRunner {
    /// Instructs the runner to enter low-power GPU idle residency.
    pub async fn enter_idle(&self) -> Result<(), InferenceError> {
        self.control.enter_idle().await
    }

    /// Instructs the runner to shut down.
    pub async fn shutdown(&self, force: bool) -> Result<(), InferenceError> {
        self.control.shutdown(force).await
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
    /// Loads (or switches to) the model specified by `req`, streaming progress events to `progress_tx`.
    pub async fn load(
        &self,
        req: LoadRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LifecycleCommand::Load {
                req,
                progress_tx,
                reply: reply_tx,
            })
            .await
            .map_err(|_| LifecycleError::ActorStopped)?;
        reply_rx.await.map_err(|_| LifecycleError::ActorStopped)?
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
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LifecycleCommand::Unload {
                req,
                reply: reply_tx,
            })
            .await
            .map_err(|_| LifecycleError::ActorStopped)?;
        reply_rx.await.map_err(|_| LifecycleError::ActorStopped)?
    }

    /// Reloads `daemon.json` and `models.json` via the configured [`ConfigLoader`].
    pub async fn reload_config(&self) -> Result<ReloadConfigResult, LifecycleError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LifecycleCommand::ReloadConfig { reply: reply_tx })
            .await
            .map_err(|_| LifecycleError::ActorStopped)?;
        reply_rx.await.map_err(|_| LifecycleError::ActorStopped)?
    }

    /// Returns the authoritative current [`DaemonLifecycleSnapshot`] (including live
    /// `keep_alive_remaining_s` when armed).
    pub async fn snapshot(&self) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LifecycleCommand::Snapshot { reply: reply_tx })
            .await
            .map_err(|_| LifecycleError::ActorStopped)?;
        reply_rx.await.map_err(|_| LifecycleError::ActorStopped)
    }
}

struct LiveRunner {
    model_id: String,
    resolved_spec: ModelSpec,
    runner_pid: Option<u32>,
    session: Arc<ModelSession>,
    control: Arc<dyn RunnerControl>,
    exit_rx: oneshot::Receiver<RunnerExit>,
    gpu_idle: bool,
    idle_entered_at: Option<TokioInstant>,
    keep_alive_override: Option<u64>,
    effective_keep_alive_secs: u64,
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
}

/// Single-writer actor owning all model lifecycle transitions, unexpected runner crash
/// handling, and the two-tier GPU idle watchdog.
pub(crate) struct LifecycleActor {
    shared: LifecycleActorShared,
    backend: Arc<dyn RunnerBackend>,
    config_loader: ConfigLoader,
    cmd_rx: mpsc::Receiver<LifecycleCommand>,
    generation: u64,
    snapshot: DaemonLifecycleSnapshot,
    live: Option<LiveRunner>,
}

impl LifecycleActor {
    pub(crate) fn create(
        shared: LifecycleActorShared,
        backend: Arc<dyn RunnerBackend>,
        config_loader: ConfigLoader,
    ) -> (Self, LifecycleHandle) {
        let (tx, cmd_rx) = mpsc::channel(32);
        let initial = DaemonLifecycleSnapshot::default();
        shared.metrics.set_daemon_lifecycle(initial.clone());
        let actor = Self {
            shared,
            backend,
            config_loader,
            cmd_rx,
            generation: 0,
            snapshot: initial,
            live: None,
        };
        (actor, LifecycleHandle { tx })
    }

    fn sync_metrics(&mut self, snapshot: DaemonLifecycleSnapshot) {
        self.snapshot = snapshot.clone();
        self.shared.metrics.set_daemon_lifecycle(snapshot);
    }

    fn compute_live_snapshot(&self) -> DaemonLifecycleSnapshot {
        let mut snap = self.snapshot.clone();
        if let Some(ref live) = self.live {
            let keep_alive_secs = read_unpoison(&self.shared.daemon_cfg)
                .effective_keep_alive_secs(live.keep_alive_override);
            if keep_alive_secs > 0 {
                if let Some(entered_at) = live.idle_entered_at {
                    let deadline = entered_at + Duration::from_secs(keep_alive_secs);
                    let now = TokioInstant::now();
                    let rem = deadline.saturating_duration_since(now).as_secs();
                    snap.keep_alive_remaining_s = Some(rem);
                }
            }
        }
        snap
    }

    fn next_idle_deadline(&self) -> (IdleAction, Option<TokioInstant>) {
        let Some(ref live) = self.live else {
            return (IdleAction::None, None);
        };
        let (idle_timeout_secs, keep_alive_secs) = {
            let cfg = read_unpoison(&self.shared.daemon_cfg);
            (
                cfg.idle_timeout_secs,
                cfg.effective_keep_alive_secs(live.keep_alive_override),
            )
        };

        if !live.gpu_idle && idle_timeout_secs > 0 {
            let deadline =
                self.shared.activity.last_activity() + Duration::from_secs(idle_timeout_secs);
            return (IdleAction::EnterIdle, Some(deadline));
        }

        if keep_alive_secs > 0 {
            let base = live
                .idle_entered_at
                .unwrap_or_else(|| self.shared.activity.last_activity());
            let deadline = base + Duration::from_secs(keep_alive_secs);
            return (IdleAction::AutoUnload, Some(deadline));
        }

        (IdleAction::None, None)
    }

    pub(crate) async fn run(mut self) {
        loop {
            let (idle_action, idle_deadline) = self.next_idle_deadline();
            let has_live = self.live.is_some();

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
                    if let Some(ref mut live) = self.live {
                        (&mut live.exit_rx).await
                    } else {
                        future::pending().await
                    }
                }, if has_live => {
                    self.handle_unexpected_exit(exit_res);
                }

                () = self.shared.activity.notified(), if has_live => {
                    self.handle_activity_wakeup();
                }

                () = async {
                    if let Some(deadline) = idle_deadline {
                        tokio::time::sleep_until(deadline).await;
                    } else {
                        future::pending::<()>().await;
                    }
                }, if idle_action != IdleAction::None => {
                    self.handle_idle_timeout(idle_action).await;
                }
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
                let res = self.handle_load(req, &progress_tx).await;
                let _ = reply.send(res);
            }
            LifecycleCommand::Unload { req, reply } => {
                let res = self.handle_unload(req, None).await;
                let _ = reply.send(res);
            }
            LifecycleCommand::ReloadConfig { reply } => {
                let res = self.handle_reload_config();
                let _ = reply.send(res);
            }
            LifecycleCommand::Snapshot { reply } => {
                let _ = reply.send(self.compute_live_snapshot());
            }
        }
    }

    fn handle_activity_wakeup(&mut self) {
        let Some(ref mut live) = self.live else {
            return;
        };
        if live.gpu_idle || live.idle_entered_at.is_some() {
            live.gpu_idle = false;
            live.idle_entered_at = None;
            let snap = DaemonLifecycleSnapshot {
                state: DaemonStateKind::Ready,
                active_model: Some(live.model_id.clone()),
                target_model: None,
                loading_stage: None,
                runner_pid: live.runner_pid,
                gpu_idle: false,
                keep_alive_remaining_s: None,
                last_error: None,
            };
            self.sync_metrics(snap);
        }
    }

    async fn handle_idle_timeout(&mut self, action: IdleAction) {
        let is_idle_now = {
            let Some(ref live) = self.live else {
                return;
            };
            self.shared.metrics.active_requests() == 0
                && self.shared.metrics.queued_requests() == 0
                && live.session.available_slots() == live.session.max_batch_size()
        };
        if !is_idle_now {
            self.shared.activity.mark_activity();
            return;
        }

        match action {
            IdleAction::None => {}
            IdleAction::EnterIdle => {
                let (control, model_id, runner_pid, session) = {
                    let Some(ref live) = self.live else {
                        return;
                    };
                    (
                        Arc::clone(&live.control),
                        live.model_id.clone(),
                        live.runner_pid,
                        Arc::clone(&live.session),
                    )
                };
                // Hold all batch slots while entering GPU idle residency so no request
                // starts concurrently with `enter_idle()`.
                let Some(permit) = session.try_acquire_all_slots() else {
                    self.shared.activity.mark_activity();
                    return;
                };
                if let Err(err) = control.enter_idle().await {
                    tracing::warn!(model = %model_id, error = %err, "runner enter_idle failed");
                }
                drop(permit);

                let keep_alive_secs = {
                    let cfg = read_unpoison(&self.shared.daemon_cfg);
                    if let Some(ref mut live) = self.live {
                        live.gpu_idle = true;
                        live.idle_entered_at = Some(TokioInstant::now());
                        cfg.effective_keep_alive_secs(live.keep_alive_override)
                    } else {
                        cfg.effective_keep_alive_secs(None)
                    }
                };
                let snap = DaemonLifecycleSnapshot {
                    state: DaemonStateKind::Ready,
                    active_model: Some(model_id),
                    target_model: None,
                    loading_stage: None,
                    runner_pid,
                    gpu_idle: true,
                    keep_alive_remaining_s: (keep_alive_secs > 0).then_some(keep_alive_secs),
                    last_error: None,
                };
                self.sync_metrics(snap);
            }
            IdleAction::AutoUnload => {
                tracing::info!("Tier-2 keep_alive_secs expired; auto-unloading active model");
                let _ = self
                    .handle_unload(
                        UnloadRequest {
                            force: false,
                            drain_timeout_secs: None,
                        },
                        None,
                    )
                    .await;
            }
        }
    }

    fn handle_unexpected_exit(&mut self, exit_res: Result<RunnerExit, oneshot::error::RecvError>) {
        let Some(live) = self.live.take() else {
            return;
        };
        let reason = match exit_res {
            Ok(exit) => match exit.exit_code {
                Some(code) => format!(
                    "runner for '{}' exited unexpectedly (code {}): {}",
                    live.model_id, code, exit.message
                ),
                None => format!(
                    "runner for '{}' exited unexpectedly: {}",
                    live.model_id, exit.message
                ),
            },
            Err(_) => format!(
                "runner for '{}' exited unexpectedly (exit channel dropped)",
                live.model_id
            ),
        };
        tracing::error!(model = %live.model_id, reason = %reason, "unexpected runner exit");

        live.session.cancel();
        *write_unpoison(&self.shared.active_session) = None;
        self.shared.metrics.on_session_stopped();

        let snap = DaemonLifecycleSnapshot {
            state: DaemonStateKind::Failed,
            active_model: None,
            target_model: Some(live.model_id),
            loading_stage: None,
            runner_pid: None,
            gpu_idle: true,
            keep_alive_remaining_s: None,
            last_error: Some(reason),
        };
        self.sync_metrics(snap);
    }

    async fn shutdown_active_runner(&mut self) {
        if let Some(live) = self.live.take() {
            live.session.cancel();
            *write_unpoison(&self.shared.active_session) = None;
            let _ = live.control.shutdown(false).await;
            if tokio::time::timeout(Duration::from_secs(3), live.exit_rx)
                .await
                .is_err()
            {
                let _ = live.control.shutdown(true).await;
            }
            self.shared.metrics.on_session_stopped();
            let snap = DaemonLifecycleSnapshot {
                state: DaemonStateKind::Unloaded,
                active_model: None,
                target_model: None,
                loading_stage: None,
                runner_pid: None,
                gpu_idle: true,
                keep_alive_remaining_s: None,
                last_error: None,
            };
            self.sync_metrics(snap);
        }
    }

    async fn drain_and_unload_live(
        &mut self,
        force: bool,
        drain_timeout_override: Option<u64>,
        target_model: Option<String>,
        progress_tx: Option<&mpsc::Sender<LifecycleProgressEvent>>,
    ) {
        let Some(live) = self.live.take() else {
            return;
        };

        let drain_secs = drain_timeout_override
            .unwrap_or_else(|| read_unpoison(&self.shared.daemon_cfg).drain_timeout_secs);

        // Transition: Ready -> Draining
        self.sync_metrics(DaemonLifecycleSnapshot {
            state: DaemonStateKind::Draining,
            active_model: Some(live.model_id.clone()),
            target_model: target_model.clone(),
            loading_stage: Some("draining".into()),
            runner_pid: live.runner_pid,
            gpu_idle: false,
            keep_alive_remaining_s: None,
            last_error: None,
        });
        if let Some(tx) = progress_tx {
            let msg = if force {
                format!(
                    "force-cancelling in-flight requests for '{}'",
                    live.model_id
                )
            } else {
                format!("draining in-flight requests for '{}'", live.model_id)
            };
            let _ = tx
                .send(LifecycleProgressEvent::draining(live.model_id.clone(), msg))
                .await;
        }

        // Wait for all GPU batch permits to return (or timeout -> escalate to force cancel).
        let effective_force = live.session.drain_active_slots(force, drain_secs).await;

        // Transition: Draining -> Unloading
        self.sync_metrics(DaemonLifecycleSnapshot {
            state: DaemonStateKind::Unloading,
            active_model: Some(live.model_id.clone()),
            target_model,
            loading_stage: Some("unloading".into()),
            runner_pid: live.runner_pid,
            gpu_idle: false,
            keep_alive_remaining_s: None,
            last_error: None,
        });
        if let Some(tx) = progress_tx {
            let _ = tx
                .send(LifecycleProgressEvent::unloading(
                    live.model_id.clone(),
                    format!("unloading '{}'", live.model_id),
                ))
                .await;
        }

        // Drop active session reference so AssistantTokenCache & RecentPromptTracker are purged.
        *write_unpoison(&self.shared.active_session) = None;

        if let Err(err) = live.control.shutdown(effective_force).await {
            tracing::warn!(
                model = %live.model_id,
                error = %err,
                "runner shutdown returned error"
            );
        }
        self.shared.metrics.on_session_stopped();
    }

    async fn handle_unload(
        &mut self,
        req: UnloadRequest,
        progress_tx: Option<&mpsc::Sender<LifecycleProgressEvent>>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        if self.live.is_some() {
            self.drain_and_unload_live(req.force, req.drain_timeout_secs, None, progress_tx)
                .await;
        } else {
            *write_unpoison(&self.shared.active_session) = None;
            self.shared.metrics.on_session_stopped();
        }

        let snap = DaemonLifecycleSnapshot {
            state: DaemonStateKind::Unloaded,
            active_model: None,
            target_model: None,
            loading_stage: None,
            runner_pid: None,
            gpu_idle: true,
            keep_alive_remaining_s: None,
            last_error: None,
        };
        self.sync_metrics(snap.clone());
        Ok(snap)
    }

    async fn handle_load(
        &mut self,
        req: LoadRequest,
        progress_tx: &mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        // Validate model exists in registry BEFORE disturbing any currently loaded model.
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
                .send(LifecycleProgressEvent::error(
                    Some(req.model_id),
                    err.to_string(),
                ))
                .await;
            return Err(err);
        };

        if let Some(ctx) = req.max_ctx {
            if ctx == 0 {
                let reason = "max_ctx must be >= 1".to_owned();
                let _ = progress_tx
                    .send(LifecycleProgressEvent::error(
                        Some(req.model_id.clone()),
                        reason.clone(),
                    ))
                    .await;
                return Err(LifecycleError::LoadFailed {
                    model_id: req.model_id,
                    reason,
                });
            }
            resolved_spec.max_ctx = Some(ctx);
        }
        if let Some(bs) = req.max_batch_size {
            if bs == 0 || bs > 8 {
                let reason = "max_batch_size must be in 1..=8".to_owned();
                let _ = progress_tx
                    .send(LifecycleProgressEvent::error(
                        Some(req.model_id.clone()),
                        reason.clone(),
                    ))
                    .await;
                return Err(LifecycleError::LoadFailed {
                    model_id: req.model_id,
                    reason,
                });
            }
            resolved_spec.max_batch_size = Some(bs);
        }

        let has_available_draft = xedeek_hf::has_available_draft(
            &resolved_spec.model,
            resolved_spec.draft_model.as_deref(),
        );

        let effective_spec_override = req.spec_enabled.or(resolved_spec.spec_enabled);

        // Validate speculative decoding requirement BEFORE disturbing any currently loaded model.
        if effective_spec_override == Some(true) && !has_available_draft {
            let reason = format!(
                "speculative decoding requested for '{}', but no `draft_model` or embedded MTP weights are present",
                req.model_id
            );
            let _ = progress_tx
                .send(LifecycleProgressEvent::error(
                    Some(req.model_id.clone()),
                    reason.clone(),
                ))
                .await;
            return Err(LifecycleError::LoadFailed {
                model_id: req.model_id,
                reason,
            });
        }

        let desired_spec = effective_spec_override.unwrap_or(has_available_draft);
        let desired_ctx = resolved_spec.max_ctx.unwrap_or(4096);
        let desired_batch = resolved_spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, 8);
        let desired_keep_alive = daemon_cfg.effective_keep_alive_secs(req.keep_alive_secs);

        // Canonicalize effective values for idempotent comparison so explicit defaults
        // match implicit defaults while any reloaded ModelSpec change triggers reload.
        let mut canonical_spec = resolved_spec.clone();
        canonical_spec.spec_enabled = Some(desired_spec);
        canonical_spec.max_ctx = Some(desired_ctx);
        canonical_spec.max_batch_size = Some(desired_batch);

        // Idempotent no-op when the requested model is already Ready with identical effective config and !force.
        if !req.force {
            if let Some(ref live) = self.live {
                if live.model_id == req.model_id
                    && live.resolved_spec == canonical_spec
                    && live.session.runtime_info.dflash2_enabled == desired_spec
                    && live.session.max_ctx() == desired_ctx
                    && live.session.max_batch_size() == desired_batch
                    && live.effective_keep_alive_secs == desired_keep_alive
                {
                    let _ = progress_tx
                        .send(LifecycleProgressEvent::ready(
                            live.model_id.clone(),
                            0.0,
                            live.runner_pid,
                        ))
                        .await;
                    return Ok(self.compute_live_snapshot());
                }
            }
        }

        // If another model (or same model with force=true or changed spec mode) is active, drain & unload first.
        if self.live.is_some() {
            self.drain_and_unload_live(
                req.force,
                req.drain_timeout_secs,
                Some(req.model_id.clone()),
                Some(progress_tx),
            )
            .await;
        }

        // Transition: Unloaded/Unloading/Failed -> Loading(M)
        self.generation += 1;
        let generation = self.generation;
        self.sync_metrics(DaemonLifecycleSnapshot {
            state: DaemonStateKind::Loading,
            active_model: None,
            target_model: Some(req.model_id.clone()),
            loading_stage: Some("spawning".into()),
            runner_pid: None,
            gpu_idle: false,
            keep_alive_remaining_s: None,
            last_error: None,
        });
        let _ = progress_tx
            .send(LifecycleProgressEvent::spawning(req.model_id.clone(), None))
            .await;

        resolved_spec.spec_enabled = effective_spec_override;
        let vision_model_path =
            xedeek_hf::vision::CpuVisionEncoder::dir_has_vision_weights(&resolved_spec.model)
                .then(|| resolved_spec.model.clone());
        let stored_spec = canonical_spec;
        let load_cancel = self.shared.shutdown.child_token();
        let spawn_req = RunnerSpawnRequest {
            model_id: req.model_id.clone(),
            spec: resolved_spec,
            daemon_cfg,
            generation,
            cancel: load_cancel.clone(),
        };

        // Forward intermediate progress events from backend while updating telemetry stage.
        let (backend_tx, mut backend_rx) = mpsc::channel::<LifecycleProgressEvent>(16);
        let fwd_metrics = Arc::clone(&self.shared.metrics);
        let fwd_model_id = req.model_id.clone();
        let fwd_caller = progress_tx.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(ev) = backend_rx.recv().await {
                fwd_metrics.set_daemon_lifecycle(DaemonLifecycleSnapshot {
                    state: DaemonStateKind::Loading,
                    active_model: None,
                    target_model: Some(fwd_model_id.clone()),
                    loading_stage: Some(ev.stage.clone()),
                    runner_pid: ev.runner_pid,
                    gpu_idle: false,
                    keep_alive_remaining_s: None,
                    last_error: None,
                });
                let _ = fwd_caller.send(ev).await;
            }
        });

        let spawn_res = self.backend.spawn_runner(spawn_req, backend_tx).await;
        let _ = forwarder.await;

        match spawn_res {
            Ok(spawned) => {
                let session = Arc::new(
                    ModelSession::new(
                        generation,
                        req.model_id.clone(),
                        spawned.session_cfg,
                        Arc::clone(&spawned.engine),
                        spawned.tokenizer,
                        self.shared.shutdown.child_token(),
                        spawned.runtime_info.clone(),
                    )
                    .with_vision_model_path(vision_model_path),
                );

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

                self.live = Some(LiveRunner {
                    model_id: req.model_id.clone(),
                    resolved_spec: stored_spec,
                    runner_pid: spawned.runner_pid,
                    session,
                    control: spawned.control,
                    exit_rx: spawned.exit_rx,
                    gpu_idle: false,
                    idle_entered_at: None,
                    keep_alive_override: req.keep_alive_secs,
                    effective_keep_alive_secs: desired_keep_alive,
                });

                let snap = DaemonLifecycleSnapshot {
                    state: DaemonStateKind::Ready,
                    active_model: Some(req.model_id.clone()),
                    target_model: None,
                    loading_stage: None,
                    runner_pid: spawned.runner_pid,
                    gpu_idle: false,
                    keep_alive_remaining_s: None,
                    last_error: None,
                };
                self.sync_metrics(snap.clone());
                let _ = progress_tx
                    .send(LifecycleProgressEvent::ready(
                        req.model_id,
                        spawned.load_ms,
                        spawned.runner_pid,
                    ))
                    .await;
                Ok(snap)
            }
            Err(err) => {
                let reason = err.to_string();
                *write_unpoison(&self.shared.active_session) = None;
                self.shared.metrics.on_session_stopped();

                let snap = DaemonLifecycleSnapshot {
                    state: DaemonStateKind::Failed,
                    active_model: None,
                    target_model: Some(req.model_id.clone()),
                    loading_stage: None,
                    runner_pid: None,
                    gpu_idle: true,
                    keep_alive_remaining_s: None,
                    last_error: Some(reason.clone()),
                };
                self.sync_metrics(snap);
                let _ = progress_tx
                    .send(LifecycleProgressEvent::error(
                        Some(req.model_id.clone()),
                        reason.clone(),
                    ))
                    .await;
                Err(LifecycleError::LoadFailed {
                    model_id: req.model_id,
                    reason,
                })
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

        Ok(ReloadConfigResult {
            models_count,
            daemon: new_cfg,
        })
    }
}
