//! Isolated per-model runner child process (`xedeek __runner`) and supervisor-side
//! [`ProcessRunnerBackend`] implementing [`xedeek_server::RunnerBackend`].

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::process::{ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio_util::sync::CancellationToken;
use xedeek_core::{DaemonConfig, ModelSpec, XdgPaths};
use xedeek_server::{
    serve_internal_runner_uds, InferenceError, InternalRunnerState, LifecycleProgressEvent,
    RunnerBackend, RunnerControl, RunnerExit, RunnerSpawnRequest, SpawnedRunner, UdsRunnerClient,
};

use crate::cli::RunnerArgs;
use crate::engine::{
    apply_spec_override, load_tokenizer_for_spec, session_config_from_spec, DefaultEngineBuilder,
};

/// Serializable launch configuration passed from the supervisor to `xedeek __runner`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerLaunchPayload {
    /// Resolved model specification for this runner generation (with `spec_enabled` already validated).
    pub spec: ModelSpec,
    /// Snapshot of the daemon configuration.
    pub daemon_cfg: DaemonConfig,
    /// Explicit XDG paths inherited from the supervisor (never ambient host env).
    pub xdg: XdgPaths,
}

/// Default maximum time to wait for a newly spawned `__runner` to pass `/internal/ready`.
pub const DEFAULT_RUNNER_STARTUP_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum size of the newline-terminated launch JSON payload read from `stdin` (4 MiB).
const MAX_LAUNCH_PAYLOAD_BYTES: u64 = 4 * 1024 * 1024;

/// Ensures a runtime directory exists with owner-only `0700` permissions.
pub fn ensure_runtime_dir_0700(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

/// Supervisor-side [`RunnerBackend`] that spawns `xedeek __runner` child processes
/// communicating over generation-scoped Unix domain sockets.
#[derive(Debug, Clone)]
pub struct ProcessRunnerBackend {
    exe_path: PathBuf,
    xdg: XdgPaths,
    mock_engine: bool,
    startup_timeout: Duration,
}

impl ProcessRunnerBackend {
    /// Creates a new [`ProcessRunnerBackend`] spawning `exe_path __runner`.
    #[must_use]
    pub fn new(exe_path: impl Into<PathBuf>, xdg: XdgPaths, mock_engine: bool) -> Self {
        Self {
            exe_path: exe_path.into(),
            xdg,
            mock_engine,
            startup_timeout: DEFAULT_RUNNER_STARTUP_TIMEOUT,
        }
    }

    /// Overrides the maximum duration to wait for `/internal/ready` before killing the runner.
    #[must_use]
    pub const fn with_startup_timeout(mut self, timeout: Duration) -> Self {
        self.startup_timeout = timeout;
        self
    }
}

struct ProcessRunnerControl {
    uds: Arc<UdsRunnerClient>,
    kill_tx: Mutex<Option<oneshot::Sender<()>>>,
    _stdin_guard: Mutex<Option<ChildStdin>>,
}

#[async_trait]
impl RunnerControl for ProcessRunnerControl {
    async fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
        self.uds.enter_idle().await
    }

    async fn shutdown(&self, force: bool) -> std::result::Result<(), InferenceError> {
        let uds_res = self.uds.shutdown(force).await;
        // Drop the stdin pipe so the runner's orphan guard also triggers cleanly.
        let _ = self._stdin_guard.lock().await.take();
        if force || uds_res.is_err() {
            if let Some(tx) = self.kill_tx.lock().await.take() {
                let _ = tx.send(());
            }
        }
        Ok(())
    }
}

#[async_trait]
impl RunnerBackend for ProcessRunnerBackend {
    async fn spawn_runner(
        &self,
        req: RunnerSpawnRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> std::result::Result<SpawnedRunner, InferenceError> {
        ensure_runtime_dir_0700(&self.xdg.runtime_dir).map_err(|e| {
            InferenceError::Execution(format!(
                "failed to prepare runtime dir {}: {e}",
                self.xdg.runtime_dir.display()
            ))
        })?;

        let mut effective_spec = req.spec.clone();
        apply_spec_override(&req.model_id, &mut effective_spec, req.spec.spec_enabled)
            .map_err(|e| InferenceError::InvalidRequest(e.to_string()))?;

        let socket_path = self.xdg.runner_socket_path(req.generation);
        let spec_for_tok = effective_spec.clone();
        let payload = RunnerLaunchPayload {
            spec: effective_spec,
            daemon_cfg: req.daemon_cfg.clone(),
            xdg: self.xdg.clone(),
        };
        let mut launch_line = serde_json::to_string(&payload).map_err(|e| {
            InferenceError::Execution(format!("serialize launch payload failed: {e}"))
        })?;
        launch_line.push('\n');

        let mut cmd = Command::new(&self.exe_path);
        cmd.arg("__runner")
            .arg("--socket")
            .arg(&socket_path)
            .arg("--model-id")
            .arg(&req.model_id)
            .stdin(Stdio::piped())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        for (var, dir) in [
            ("XDG_CONFIG_HOME", self.xdg.config_dir.parent()),
            ("XDG_STATE_HOME", self.xdg.state_dir.parent()),
            ("XDG_CACHE_HOME", self.xdg.cache_dir.parent()),
            ("XDG_DATA_HOME", self.xdg.data_dir.parent()),
            ("XDG_RUNTIME_DIR", self.xdg.runtime_dir.parent()),
        ] {
            if let Some(parent) = dir.filter(|p| p.is_absolute()) {
                cmd.env(var, parent);
            }
        }
        if self.mock_engine {
            cmd.arg("--mock-engine");
        }

        let t0 = Instant::now();
        let mut child = cmd.spawn().map_err(|e| {
            InferenceError::Execution(format!(
                "failed to spawn runner `{}`: {e}",
                self.exe_path.display()
            ))
        })?;
        let runner_pid = child.id();
        let mut child_stdin = child.stdin.take();
        if let Some(ref mut stdin) = child_stdin {
            if let Err(e) = stdin.write_all(launch_line.as_bytes()).await {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(InferenceError::Execution(format!(
                    "failed to write runner launch payload to stdin: {e}"
                )));
            }
            if let Err(e) = stdin.flush().await {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(InferenceError::Execution(format!(
                    "failed to flush runner launch payload to stdin: {e}"
                )));
            }
        }

        let _ = progress_tx
            .send(LifecycleProgressEvent::spawning(&req.model_id, runner_pid))
            .await;
        let _ = progress_tx
            .send(LifecycleProgressEvent::loading(
                &req.model_id,
                "waiting for runner ready",
                runner_pid,
            ))
            .await;

        let uds_client = Arc::new(UdsRunnerClient::new(&socket_path));
        let startup_deadline = tokio::time::Instant::now() + self.startup_timeout;
        let ready_info = loop {
            if req.cancel.is_cancelled() {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(InferenceError::Execution("runner spawn cancelled".into()));
            }
            if tokio::time::Instant::now() >= startup_deadline {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(InferenceError::Execution(format!(
                    "runner startup timed out after {}s",
                    self.startup_timeout.as_secs()
                )));
            }
            if let Ok(Some(status)) = child.try_wait() {
                return Err(InferenceError::Execution(format!(
                    "runner process exited prematurely during load ({status})"
                )));
            }
            match uds_client.ready().await {
                Ok(info) => break info,
                Err(_) => {
                    tokio::select! {
                        biased;
                        () = req.cancel.cancelled() => {
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            return Err(InferenceError::Execution("runner spawn cancelled".into()));
                        }
                        () = tokio::time::sleep_until(startup_deadline) => {
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            return Err(InferenceError::Execution(format!(
                                "runner startup timed out after {}s",
                                self.startup_timeout.as_secs()
                            )));
                        }
                        () = tokio::time::sleep(Duration::from_millis(25)) => {}
                    }
                }
            }
        };

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mock_engine = self.mock_engine;
        let tokenizer = tokio::task::spawn_blocking(move || {
            load_tokenizer_for_spec(&spec_for_tok, mock_engine)
        })
        .await
        .map_err(|e| InferenceError::Execution(format!("tokenizer load task panicked: {e}")))?
        .map_err(|e| InferenceError::Execution(format!("tokenizer load failed: {e}")))?;

        let (exit_tx, exit_rx) = oneshot::channel::<RunnerExit>();
        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();
        let sock_cleanup = socket_path.clone();

        tokio::spawn(async move {
            let exit = tokio::select! {
                status_res = child.wait() => {
                    match status_res {
                        Ok(status) => RunnerExit {
                            exit_code: status.code(),
                            message: format!("runner exited ({status})"),
                        },
                        Err(err) => RunnerExit {
                            exit_code: None,
                            message: format!("runner wait error: {err}"),
                        },
                    }
                }
                _ = &mut kill_rx => {
                    let _ = child.kill().await;
                    let status = child.wait().await.ok();
                    RunnerExit {
                        exit_code: status.and_then(|s| s.code()),
                        message: "runner terminated by supervisor".into(),
                    }
                }
            };
            let _ = fs::remove_file(&sock_cleanup);
            let _ = exit_tx.send(exit);
        });

        let control = Arc::new(ProcessRunnerControl {
            uds: Arc::clone(&uds_client),
            kill_tx: Mutex::new(Some(kill_tx)),
            _stdin_guard: Mutex::new(child_stdin),
        });

        Ok(SpawnedRunner {
            runner_pid,
            engine: uds_client,
            tokenizer,
            runtime_info: ready_info.runtime_info,
            session_cfg: ready_info.session_cfg,
            load_ms,
            exit_rx,
            control,
        })
    }
}

/// Entrypoint for the hidden `xedeek __runner` subprocess.
///
/// Reads a single newline-terminated [`RunnerLaunchPayload`] JSON line from `stdin`,
/// then hands `stdin` to a dedicated EOF orphan-guard thread so if the parent supervisor
/// dies (even via `SIGKILL`), this runner exits immediately and releases GPU VRAM.
pub async fn run_runner_subprocess(args: &RunnerArgs) -> Result<()> {
    let mut stdin_reader = BufReader::new(std::io::stdin());
    let mut launch_line = String::new();
    let read_bytes = (&mut stdin_reader)
        .take(MAX_LAUNCH_PAYLOAD_BYTES + 1)
        .read_line(&mut launch_line)
        .context("failed to read runner launch payload from stdin")?;
    if read_bytes == 0 {
        bail!("supervisor closed stdin before delivering runner launch payload");
    }
    if (read_bytes as u64) > MAX_LAUNCH_PAYLOAD_BYTES {
        bail!("runner launch payload exceeded maximum size of {MAX_LAUNCH_PAYLOAD_BYTES} bytes");
    }
    let payload: RunnerLaunchPayload = serde_json::from_str(launch_line.trim())
        .context("invalid runner launch payload JSON on stdin")?;

    let orphan_cancel = CancellationToken::new();
    let orphan_trigger = orphan_cancel.clone();
    std::thread::Builder::new()
        .name("xedeek-orphan-guard".into())
        .spawn(move || {
            let mut buf = [0u8; 64];
            loop {
                match stdin_reader.read(&mut buf) {
                    Ok(0) | Err(_) => {
                        orphan_trigger.cancel();
                        // Give graceful shutdown a brief window, then hard-exit to guarantee VRAM release.
                        std::thread::sleep(Duration::from_millis(250));
                        std::process::exit(0);
                    }
                    Ok(_) => {}
                }
            }
        })
        .context("failed to spawn stdin orphan-guard thread")?;

    let xdg = payload.xdg;
    let spec = payload.spec;
    let session_cfg = session_config_from_spec(&spec, &payload.daemon_cfg);

    let model_id = args.model_id.clone();
    let daemon_cfg = payload.daemon_cfg.clone();
    let mock_engine = args.mock_engine;

    let engine = tokio::task::spawn_blocking(move || {
        DefaultEngineBuilder.build(&model_id, &spec, &daemon_cfg, &xdg, mock_engine)
    })
    .await
    .context("engine build task panicked")??;

    let idle_engine = Arc::clone(&engine);
    let state = Arc::new(
        InternalRunnerState::new(
            args.model_id.clone(),
            Arc::clone(&engine).as_inference_engine(),
            session_cfg,
        )
        .with_enter_idle(move || idle_engine.enter_idle()),
    );

    let shutdown_state = Arc::clone(&state);
    tokio::spawn(async move {
        orphan_cancel.cancelled().await;
        tracing::info!("supervisor stdin closed; shutting down runner");
        shutdown_state.trigger_shutdown();
    });

    if let Some(parent) = args.socket.parent() {
        if !parent.as_os_str().is_empty() {
            ensure_runtime_dir_0700(parent)?;
        }
    }

    serve_internal_runner_uds(&args.socket, state)
        .await
        .with_context(|| {
            format!(
                "internal runner UDS server failed on {}",
                args.socket.display()
            )
        })
}
