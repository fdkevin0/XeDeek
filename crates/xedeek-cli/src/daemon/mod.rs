//! Foreground daemon supervisor (`xedeek daemon run`) coordinating TCP data plane,
//! UDS control plane (`0600`), `sd_notify` lifecycle notifications, and graceful signal handling.

pub mod notify;
pub mod runner;
pub(crate) mod systemd;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use xedeek_core::ModelRegistry;
use xedeek_server::DaemonConfig;
use xedeek_server::{
    bind_control_uds, serve_control_uds_listener, serve_daemon_tcp, xdg_config_loader,
    ConfigLoader, DaemonState, LifecycleProgressEvent, LoadRequest,
};
use xedeek_sys::XdgPaths;

use crate::cli::{apply_cli_gpu_device, DaemonRunArgs, DcBoxCliArgs};
use crate::engine::load_embedding_session;
use crate::runner::{ensure_runtime_dir_0700, ProcessRunnerBackend};

/// Handle to a running daemon supervisor instance (used by CLI and Tier 1 integration tests).
pub struct DaemonHandle {
    /// Bound TCP data-plane address (useful when binding port `0` in tests).
    pub addr: SocketAddr,
    /// Bound Unix domain control socket path (`daemon.sock`).
    pub socket_path: PathBuf,
    /// Shared long-lived daemon state.
    pub state: Arc<DaemonState>,
    tcp_task: JoinHandle<std::io::Result<()>>,
    uds_task: JoinHandle<std::io::Result<()>>,
    actor_task: JoinHandle<()>,
}

impl DaemonHandle {
    /// Triggers graceful daemon shutdown (stops TCP/UDS listeners and unloads active runner).
    pub fn shutdown(&self) {
        self.state.trigger_shutdown();
    }

    /// Waits for TCP, UDS, and lifecycle actor tasks to finish shutting down.
    pub async fn wait(self) -> Result<()> {
        self.tcp_task
            .await
            .context("TCP data-plane task panicked")?
            .context("TCP data-plane exited with error")?;
        self.uds_task
            .await
            .context("UDS control-plane task panicked")?
            .context("UDS control-plane exited with error")?;
        self.actor_task
            .await
            .context("lifecycle actor task panicked")?;
        Ok(())
    }
}

/// Starts the daemon supervisor with explicit [`DaemonConfig`], [`ModelRegistry`],
/// [`XdgPaths`], runner executable path, and [`ConfigLoader`].
pub async fn start_daemon_supervisor(
    daemon_cfg: DaemonConfig,
    registry: ModelRegistry,
    xdg: XdgPaths,
    exe_path: PathBuf,
    mock_engine: bool,
    config_loader: ConfigLoader,
) -> Result<DaemonHandle> {
    start_daemon_supervisor_with_device(
        daemon_cfg,
        registry,
        xdg,
        exe_path,
        mock_engine,
        None,
        config_loader,
    )
    .await
}

async fn start_daemon_supervisor_with_device(
    mut daemon_cfg: DaemonConfig,
    registry: ModelRegistry,
    xdg: XdgPaths,
    exe_path: PathBuf,
    mock_engine: bool,
    device: Option<String>,
    config_loader: ConfigLoader,
) -> Result<DaemonHandle> {
    let embedding_refs = daemon_cfg.embedding_models().to_vec();
    let models_dir = daemon_cfg.effective_models_dir(&xdg);
    let moe_cpu_threads = daemon_cfg.moe_cpu_threads;
    let mut loaded_embeddings = Vec::with_capacity(embedding_refs.len());
    for emb_ref in embedding_refs {
        let reg = registry.clone();
        let mdir = models_dir.clone();
        let session = tokio::task::spawn_blocking(move || {
            load_embedding_session(&emb_ref, &reg, &mdir, moe_cpu_threads, mock_engine)
        })
        .await
        .context("embedding model load task panicked")??;
        loaded_embeddings.push(session);
    }

    ensure_runtime_dir_0700(&xdg.runtime_dir).with_context(|| {
        format!(
            "failed to prepare runtime directory {}",
            xdg.runtime_dir.display()
        )
    })?;

    let socket_path = daemon_cfg.effective_socket_path(&xdg);
    let bind_addr = daemon_cfg.bind_addr();
    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("failed to bind HTTP data plane on {bind_addr}"))?;
    let addr = listener.local_addr()?;
    daemon_cfg
        .record_bound_addr(addr)
        .context("failed to record bound daemon listener address")?;

    let uds_listener = bind_control_uds(&socket_path).with_context(|| {
        format!(
            "failed to bind control UDS socket at {}",
            socket_path.display()
        )
    })?;

    let backend =
        Arc::new(ProcessRunnerBackend::new(exe_path, xdg.clone(), mock_engine).with_device(device));
    let (state, actor_task) =
        DaemonState::start_with_xdg(daemon_cfg, registry, xdg, backend, config_loader);
    for session in loaded_embeddings {
        state.register_embedding_model(session);
    }

    let tcp_state = Arc::clone(&state);
    let tcp_task = tokio::spawn(async move { serve_daemon_tcp(listener, tcp_state).await });

    let uds_path = socket_path.clone();
    let uds_state = Arc::clone(&state);
    let uds_task = tokio::spawn(async move {
        serve_control_uds_listener(uds_listener, &uds_path, uds_state).await
    });

    Ok(DaemonHandle {
        addr,
        socket_path,
        state,
        tcp_task,
        uds_task,
        actor_task,
    })
}

fn config_loader_for(
    daemon_cfg_path: Option<&Path>,
    xdg: &XdgPaths,
    force_zero_host_kv: bool,
    dc_box_override: DcBoxCliArgs,
    cli_embedding_models: Vec<String>,
) -> ConfigLoader {
    let base: ConfigLoader = if let Some(cfg_path) = daemon_cfg_path {
        let cfg_path = cfg_path.to_path_buf();
        let models_path = cfg_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| xdg.models_registry_path(), |dir| dir.join("models.json"));
        Arc::new(move || {
            let daemon = DaemonConfig::load_or_default(&cfg_path)?;
            let models = ModelRegistry::load_or_empty(&models_path)?;
            Ok((daemon, models))
        })
    } else {
        xdg_config_loader(xdg.clone())
    };
    if !force_zero_host_kv && !dc_box_override.is_set() && cli_embedding_models.is_empty() {
        return base;
    }
    Arc::new(move || {
        let (mut daemon, models) = base()?;
        if force_zero_host_kv {
            daemon.enable_zero_host_kv()?;
        }
        if let Some(dc_box) = dc_box_override.merge_into(daemon.dc_box) {
            daemon.set_dc_box(dc_box)?;
        }
        if !cli_embedding_models.is_empty() {
            daemon.add_embedding_models(&cli_embedding_models)?;
        }
        Ok((daemon, models))
    })
}

/// Runs `xedeek daemon run` in the foreground until `SIGINT` or `SIGTERM`.
pub async fn run_daemon_foreground(args: &DaemonRunArgs) -> Result<()> {
    let forwarded_device = apply_cli_gpu_device(args.device.as_deref())?;
    let _ = args.dc_box.override_config()?;
    let xdg = XdgPaths::from_env();
    let config_loader = config_loader_for(
        args.config.as_deref(),
        &xdg,
        args.zero_host_kv,
        args.dc_box,
        args.embedding_models.clone(),
    );
    let (daemon_cfg, registry) =
        config_loader().context("failed to load daemon.json / models.json configuration")?;

    let default_model = daemon_cfg.default_model.clone();
    let exe_path = std::env::current_exe().context("failed to locate current xedeek executable")?;

    let handle = start_daemon_supervisor_with_device(
        daemon_cfg,
        registry,
        xdg,
        exe_path,
        args.mock_engine,
        forwarded_device,
        config_loader,
    )
    .await?;

    tracing::info!(
        http = %format!("http://{}", handle.addr),
        control_socket = %handle.socket_path.display(),
        mock_engine = args.mock_engine,
        "xedeek daemon started"
    );

    if let Err(err) = notify::notify_ready() {
        tracing::warn!(error = %err, "sd_notify READY=1 failed");
    }

    if let Some(model_id) = default_model {
        let state = Arc::clone(&handle.state);
        tokio::spawn(async move {
            let (tx, mut rx) = mpsc::channel::<LifecycleProgressEvent>(16);
            let log_task = tokio::spawn(async move {
                while let Some(ev) = rx.recv().await {
                    tracing::info!(
                        stage = %ev.stage,
                        model = ?ev.model_id,
                        message = ?ev.message,
                        "auto-load progress"
                    );
                }
            });
            let req = LoadRequest {
                model_id: model_id.clone(),
                ..LoadRequest::default()
            };
            if let Err(err) = state.load_model(req, tx).await {
                tracing::error!(model = %model_id, error = %err, "default_model auto-load failed");
            }
            let _ = log_task.await;
        });
    }

    let mut sigterm =
        signal(SignalKind::terminate()).context("failed to register SIGTERM handler")?;
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("received SIGINT; shutting down daemon");
        }
        _ = sigterm.recv() => {
            tracing::info!("received SIGTERM; shutting down daemon");
        }
    }

    let _ = notify::notify_stopping();
    handle.shutdown();
    handle.wait().await
}
