//! Long-lived [`DaemonState`] container spanning the lifetime of the `xedeek serve`
//! daemon process across zero, one, or many sequential [`ModelSession`]s.

use std::sync::{Arc, RwLock};

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use xedeek_core::{DaemonConfig, ModelRegistry, XdgPaths};
use xedeek_runtime::telemetry::{
    DaemonLifecycleSnapshot, ModelRuntimeInfo, RuntimeStatus, ServerMetrics, SessionLogger,
    TelemetryProbePaths,
};

use crate::lifecycle::{
    ConfigLoader, LifecycleActor, LifecycleActorShared, LifecycleError, LifecycleHandle,
    LifecycleProgressEvent, LoadRequest, ReloadConfigResult, RunnerBackend, UnloadRequest,
};
use crate::read_unpoison;
use crate::session::{ActivityTracker, ChatContext, ModelSession};

/// Long-lived daemon state shared across the TCP data-plane router, the UDS
/// control-plane router, and the background `LifecycleActor`.
pub struct DaemonState {
    daemon_cfg: Arc<RwLock<DaemonConfig>>,
    models_registry: Arc<RwLock<ModelRegistry>>,
    session_logger: Arc<SessionLogger>,
    metrics: Arc<ServerMetrics>,
    active_session: Arc<RwLock<Option<Arc<ModelSession>>>>,
    lifecycle: Arc<LifecycleHandle>,
    shutdown: CancellationToken,
    activity: Arc<ActivityTracker>,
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
    /// Starts a new [`DaemonState`] and spawns its single-writer `LifecycleActor` on the
    /// active Tokio runtime.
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

    /// Starts a new [`DaemonState`] bound to explicit [`XdgPaths`] and spawns its
    /// single-writer `LifecycleActor` on the active Tokio runtime.
    #[must_use]
    pub fn start_with_xdg(
        daemon_cfg: DaemonConfig,
        models_registry: ModelRegistry,
        xdg: XdgPaths,
        backend: Arc<dyn RunnerBackend>,
        config_loader: ConfigLoader,
    ) -> (Arc<Self>, JoinHandle<()>) {
        let log_dir = daemon_cfg
            .session_log_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let max_bytes = (daemon_cfg.session_log_max_mb.max(1) as usize) * 1024 * 1024;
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
        Self::start_with_services_and_xdg(
            daemon_cfg,
            models_registry,
            xdg,
            session_logger,
            metrics,
            backend,
            config_loader,
        )
    }

    /// Starts a new [`DaemonState`] using caller-provided [`XdgPaths`], [`SessionLogger`], and
    /// [`ServerMetrics`], and spawns its single-writer `LifecycleActor` on the active Tokio runtime.
    #[must_use]
    pub fn start_with_services_and_xdg(
        daemon_cfg: DaemonConfig,
        models_registry: ModelRegistry,
        xdg: XdgPaths,
        session_logger: Arc<SessionLogger>,
        metrics: Arc<ServerMetrics>,
        backend: Arc<dyn RunnerBackend>,
        config_loader: ConfigLoader,
    ) -> (Arc<Self>, JoinHandle<()>) {
        let daemon_cfg = Arc::new(RwLock::new(daemon_cfg));
        let models_registry = Arc::new(RwLock::new(models_registry));
        let active_session = Arc::new(RwLock::new(None));
        let shutdown = CancellationToken::new();
        let activity = Arc::new(ActivityTracker::new());

        let shared = LifecycleActorShared {
            daemon_cfg: Arc::clone(&daemon_cfg),
            models_registry: Arc::clone(&models_registry),
            xdg,
            metrics: Arc::clone(&metrics),
            active_session: Arc::clone(&active_session),
            activity: Arc::clone(&activity),
            shutdown: shutdown.clone(),
        };
        let (actor, handle) = LifecycleActor::create(shared, backend, config_loader);
        let actor_task = tokio::spawn(actor.run());

        let state = Arc::new(Self {
            daemon_cfg,
            models_registry,
            session_logger,
            metrics,
            active_session,
            lifecycle: Arc::new(handle),
            shutdown,
            activity,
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

    /// Returns the [`LifecycleHandle`] for sending serialized lifecycle commands.
    #[must_use]
    pub fn lifecycle(&self) -> &Arc<LifecycleHandle> {
        &self.lifecycle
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
    ///
    /// # Errors
    ///
    /// Returns [`LifecycleError`] if the model fails to load or the actor has stopped.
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
            if let Err(err) = lifecycle.load(req, progress_tx.clone()).await {
                if matches!(err, LifecycleError::ActorStopped) {
                    let _ = progress_tx
                        .send(LifecycleProgressEvent::error(
                            Some(model_id),
                            err.to_string(),
                        ))
                        .await;
                }
            }
        });
        progress_rx
    }

    /// Unloads the active model via the lifecycle actor.
    ///
    /// # Errors
    ///
    /// Returns [`LifecycleError`] if the lifecycle actor is unavailable or fails.
    pub async fn unload_model(
        &self,
        req: UnloadRequest,
    ) -> Result<DaemonLifecycleSnapshot, LifecycleError> {
        self.lifecycle.unload_with(req).await
    }

    /// Reloads daemon and model registry configuration via the lifecycle actor.
    ///
    /// # Errors
    ///
    /// Returns [`LifecycleError`] if config reload or actor communication fails.
    pub async fn reload_config(&self) -> Result<ReloadConfigResult, LifecycleError> {
        self.lifecycle.reload_config().await
    }

    /// Returns the current [`DaemonLifecycleSnapshot`] from [`ServerMetrics`].
    #[must_use]
    pub fn lifecycle_snapshot(&self) -> DaemonLifecycleSnapshot {
        self.metrics.daemon_lifecycle()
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

    /// Builds a [`ChatContext`] bound to `session` and this daemon's telemetry/activity tracker.
    pub(crate) fn chat_context_for(&self, session: Arc<ModelSession>) -> ChatContext {
        ChatContext::new(
            session,
            Arc::clone(&self.metrics),
            Arc::clone(&self.session_logger),
            Some(Arc::clone(&self.activity)),
        )
    }

    /// Renders Prometheus exposition text on a blocking worker.
    pub(crate) async fn render_prometheus(&self) -> Result<String, tokio::task::JoinError> {
        let metrics = Arc::clone(&self.metrics);
        tokio::task::spawn_blocking(move || metrics.render_prometheus()).await
    }

    /// Renders the `/api/metrics` dashboard JSON on a blocking worker.
    pub(crate) async fn render_metrics_json(
        &self,
    ) -> Result<serde_json::Value, tokio::task::JoinError> {
        let metrics = Arc::clone(&self.metrics);
        tokio::task::spawn_blocking(move || metrics.render_json()).await
    }
}
