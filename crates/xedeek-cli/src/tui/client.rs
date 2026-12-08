//! Async HTTP/UDS & atomic local registry bridge for `xedeek tui`, built on [`HttpDaemonClient`].

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use xedeek_core::{DaemonConfig, ModelFamily, ModelRegistry, ModelSpec, XdgPaths};
use xedeek_hf::{inspect_hf_dir, RepoDownloadProgress};
use xedeek_server::LoadRequest;

use crate::cli::PullArgs;
use crate::client::{
    collect_limited_body, read_sse_stream, DaemonControlClient, HttpDaemonClient, SseDelta,
    MAX_HTTP_RESPONSE_BYTES,
};
use crate::pull::run_pull_with_progress;

use super::state::{ChatRole, ChatSubmitPayload, ModelRow, TelemetrySnapshot, TuiEvent, TurnStats};

type FamilyCache = Arc<Mutex<HashMap<PathBuf, (Option<ModelFamily>, String)>>>;

/// Resolved daemon HTTP + UDS connection target and local XDG configuration paths.
#[derive(Debug, Clone)]
pub(super) struct TuiClient {
    pub(super) base_url: String,
    http: HttpDaemonClient,
    socket_path: PathBuf,
    xdg: XdgPaths,
    family_cache: FamilyCache,
}

impl TuiClient {
    /// Builds a [`TuiClient`] from optional `--base-url` and local `XdgPaths`.
    pub(super) fn from_config(base_url_override: Option<&str>, xdg: &XdgPaths) -> Result<Self> {
        let cfg_path = xdg.daemon_config_path();
        let daemon_cfg = DaemonConfig::load_or_default(&cfg_path)
            .with_context(|| format!("failed to load {}", cfg_path.display()))?;
        let socket_path = daemon_cfg.effective_socket_path(xdg);
        let default_url = daemon_cfg.endpoint_url();
        let http = HttpDaemonClient::new(
            base_url_override.unwrap_or(&default_url),
            Duration::from_millis(800),
            None,
        )?;
        Ok(Self {
            base_url: http.base_url().to_owned(),
            http,
            socket_path,
            xdg: xdg.clone(),
            family_cache: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Queries daemon UDS status + HTTP `/api/metrics` + local `models.json` registry.
    pub(super) async fn poll_telemetry(&self) -> (TelemetrySnapshot, Vec<ModelRow>, Vec<String>) {
        let mut snap = TelemetrySnapshot::default();
        let mut warnings = Vec::new();
        let control = DaemonControlClient::new(&self.socket_path);
        if let Ok(Ok(st)) = timeout(Duration::from_millis(800), control.status()).await {
            snap.connected = true;
            st.lifecycle
                .state
                .as_str()
                .clone_into(&mut snap.daemon_state);
            snap.active_model = st.lifecycle.active_model.or(st.lifecycle.target_model);
            snap.vram_used_bytes = st.vram_used_bytes;
            snap.vram_cap_bytes = st.vram_cap_bytes;
            snap.spec_enabled = st.spec_enabled;
            snap.max_ctx = st.max_ctx;
            snap.available_slots = st.available_slots;
            snap.max_batch_size = st.max_batch_size;
        }

        if let Ok(metrics) = self.http.fetch_api_metrics().await {
            snap.connected = true;
            if snap.daemon_state.is_empty() {
                if let Some(s) = metrics.pointer("/daemon/state").and_then(Value::as_str) {
                    s.clone_into(&mut snap.daemon_state);
                }
            }
            if snap.active_model.is_none() {
                snap.active_model = metrics
                    .pointer("/daemon/active_model")
                    .or_else(|| metrics.pointer("/runtime/model_name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
            }
            if snap.vram_used_bytes == 0 {
                snap.vram_used_bytes = metrics
                    .pointer("/runtime/vram_used_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
            if snap.vram_cap_bytes == 0 {
                snap.vram_cap_bytes = metrics
                    .pointer("/runtime/vram_cap_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
            snap.live_tok_s = metrics
                .pointer("/active/live_tok_s")
                .and_then(Value::as_f64)
                .filter(|&v| v.is_finite() && v > 0.0);
            snap.last_ttft_ms = metrics
                .pointer("/slo/ttft_ms/p50")
                .and_then(Value::as_f64)
                .filter(|&v| v.is_finite() && v > 0.0);
        }

        let daemon_path = self.xdg.daemon_config_path();
        let daemon_cfg = DaemonConfig::load_or_default(&daemon_path).unwrap_or_else(|err| {
            let msg = format!("warning: failed to load {}: {err}", daemon_path.display());
            tracing::warn!("{msg}");
            warnings.push(msg);
            DaemonConfig::default()
        });
        snap.default_model.clone_from(&daemon_cfg.default_model);
        let models_dir = daemon_cfg.effective_models_dir(&self.xdg);
        let registry_path = self.xdg.models_registry_path();
        let registry = ModelRegistry::load_or_empty(&registry_path).unwrap_or_else(|err| {
            let msg = format!("warning: failed to load {}: {err}", registry_path.display());
            tracing::warn!("{msg}");
            warnings.push(msg);
            ModelRegistry::new()
        });

        let models: Vec<ModelRow> = registry
            .iter()
            .map(|(id, spec)| {
                let resolved = spec.resolve_paths(&models_dir);
                let local_ready = resolved.model.is_dir();
                let (family, arch_label) = if local_ready {
                    self.cached_family(&resolved.model)
                } else {
                    (None, "missing".to_owned())
                };
                ModelRow {
                    id: id.to_owned(),
                    spec: spec.clone(),
                    active: snap.active_model.as_deref() == Some(id),
                    is_default: daemon_cfg.default_model.as_deref() == Some(id),
                    local_ready,
                    family,
                    arch_label,
                }
            })
            .collect();
        (snap, models, warnings)
    }

    fn cached_family(&self, model_dir: &PathBuf) -> (Option<ModelFamily>, String) {
        if let Ok(guard) = self.family_cache.lock() {
            if let Some(cached) = guard.get(model_dir) {
                return cached.clone();
            }
        }
        let inspected = inspect_hf_dir(model_dir).map_or_else(
            |_| (None, "unknown".to_owned()),
            |m| {
                (
                    Some(m.family),
                    format!("{} ({}L)", m.family.as_str(), m.config.num_hidden_layers),
                )
            },
        );
        if let Ok(mut guard) = self.family_cache.lock() {
            guard.insert(model_dir.clone(), inspected.clone());
        }
        inspected
    }

    /// Streams `/v1/chat/completions` SSE tokens into `tx` with immediate `cancel` support.
    pub(super) async fn stream_chat(
        &self,
        payload: ChatSubmitPayload,
        cancel: CancellationToken,
        tx: UnboundedSender<TuiEvent>,
    ) {
        if let Err(err) = self.stream_chat_inner(payload, cancel, &tx).await {
            let _ = tx.send(TuiEvent::StreamFailed(err.to_string()));
        }
    }

    async fn stream_chat_inner(
        &self,
        payload: ChatSubmitPayload,
        cancel: CancellationToken,
        tx: &UnboundedSender<TuiEvent>,
    ) -> Result<()> {
        let messages: Vec<Value> = payload
            .messages
            .iter()
            .map(|(role, content)| {
                let role_str = match role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                json!({ "role": role_str, "content": content })
            })
            .collect();

        let mut body_map = Map::from_iter([
            ("model".to_owned(), json!(payload.model)),
            ("messages".to_owned(), Value::Array(messages)),
            ("stream".to_owned(), json!(true)),
            (
                "stream_options".to_owned(),
                json!({ "include_usage": true }),
            ),
            (
                "temperature".to_owned(),
                json!(payload.sampling.temperature),
            ),
            ("top_p".to_owned(), json!(payload.sampling.top_p)),
            ("top_k".to_owned(), json!(payload.sampling.top_k)),
            ("max_tokens".to_owned(), json!(payload.sampling.max_tokens)),
            (
                "chat_template_kwargs".to_owned(),
                json!({ "enable_thinking": payload.sampling.enable_thinking }),
            ),
        ]);
        if payload.sampling.min_p > 0.0 {
            body_map.insert("min_p".to_owned(), json!(payload.sampling.min_p));
        }
        let body_bytes = serde_json::to_vec(&Value::Object(body_map))
            .context("failed to serialize chat body")?;
        let req = self.http.build_request(
            "POST",
            &self.http.v1_path("/chat/completions"),
            Some(body_bytes),
        )?;

        let started = Instant::now();
        let (resp, conn_task) = tokio::select! {
            () = cancel.cancelled() => {
                let _ = tx.send(TuiEvent::StreamFinished {
                    stats: TurnStats { cancelled: true, ..TurnStats::default() },
                });
                return Ok(());
            }
            res = self.http.send_raw(req) => res?,
        };
        let status = resp.status();
        let mut resp_body = resp.into_body();
        if !status.is_success() {
            let raw =
                collect_limited_body(resp_body, MAX_HTTP_RESPONSE_BYTES, "chat error body").await?;
            let parsed: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
            let msg = parsed
                .pointer("/error/message")
                .and_then(Value::as_str)
                .map_or_else(|| String::from_utf8_lossy(&raw).into_owned(), str::to_owned);
            bail!("HTTP {}: {msg}", status.as_u16());
        }

        let summary = read_sse_stream(&mut resp_body, Some(started), Some(&cancel), |delta| {
            let ev = match delta {
                SseDelta::Reasoning(r) => TuiEvent::StreamReasoning(r.to_owned()),
                SseDelta::Content(c) => TuiEvent::StreamContent(c.to_owned()),
            };
            let _ = tx.send(ev);
        })
        .await?;
        if summary.cancelled {
            conn_task.abort();
        }

        let completion_tokens = summary
            .completion_tokens
            .unwrap_or(summary.sse_token_chunks as u64);
        let server_tok_s = summary
            .timings
            .as_ref()
            .and_then(|t| t["predicted_per_second"].as_f64())
            .filter(|&v| v.is_finite() && v > 0.0);
        let decode_tok_s = server_tok_s.or_else(|| {
            let decode_ms: f64 = summary.itl_ms.iter().sum();
            (completion_tokens > 1 && decode_ms > 0.0)
                .then(|| ((completion_tokens - 1) as f64) / (decode_ms / 1000.0))
        });

        let _ = tx.send(TuiEvent::StreamFinished {
            stats: TurnStats {
                ttft_ms: summary.ttft_ms,
                decode_tok_s,
                completion_tokens,
                cached_tokens: summary.cached_tokens,
                cancelled: summary.cancelled,
            },
        });
        Ok(())
    }

    /// Saves `spec` atomically to `models.json`, notifies the daemon, and optionally hot-reloads.
    pub(super) async fn save_model_spec(
        &self,
        model_id: String,
        spec: Box<ModelSpec>,
        reload: bool,
        tx: UnboundedSender<TuiEvent>,
    ) {
        match save_model_spec_atomic(&self.xdg, &model_id, &spec) {
            Ok(()) => {
                let _ = DaemonControlClient::new(&self.socket_path)
                    .reload_config()
                    .await;
                let _ = tx.send(TuiEvent::SpecSaved {
                    model_id: model_id.clone(),
                    spec,
                    result: Ok(format!("Saved '{model_id}' to models.json")),
                });
                if reload {
                    self.switch_model(model_id, tx).await;
                }
            }
            Err(err) => {
                let _ = tx.send(TuiEvent::SpecSaved {
                    model_id,
                    spec,
                    result: Err(err.to_string()),
                });
            }
        }
    }

    /// Switches or reloads `model_id` via daemon UDS `POST /v1/daemon/load` NDJSON stream.
    pub(super) async fn switch_model(&self, model_id: String, tx: UnboundedSender<TuiEvent>) {
        let req = LoadRequest {
            model_id: model_id.clone(),
            ..LoadRequest::default()
        };
        let tx_ev = tx.clone();
        let res = DaemonControlClient::new(&self.socket_path)
            .load_stream(&req, |ev| {
                let msg = ev.message.as_deref().unwrap_or(ev.stage.as_str());
                let _ = tx_ev.send(TuiEvent::LoadProgress(format!("{model_id}: {msg}")));
            })
            .await;
        let result = res
            .map(|_| format!("Active model ready: {model_id}"))
            .map_err(|e| e.to_string());
        let _ = tx.send(TuiEvent::LoadFinished { model_id, result });
    }

    /// Sets `default_model` in `daemon.json` atomically and reloads daemon config.
    pub(super) async fn set_default_model(&self, model_id: String, tx: UnboundedSender<TuiEvent>) {
        let msg = match set_default_model_atomic(&self.xdg, &model_id) {
            Ok(()) => {
                let _ = DaemonControlClient::new(&self.socket_path)
                    .reload_config()
                    .await;
                Ok(format!("Default model set to '{model_id}' in daemon.json"))
            }
            Err(err) => Err(err.to_string()),
        };
        let _ = tx.send(TuiEvent::RegistryActionDone(msg));
    }

    /// Unregisters `model_id` from `models.json` atomically (NEVER deletes disk weights).
    pub(super) async fn unregister_model(&self, model_id: String, tx: UnboundedSender<TuiEvent>) {
        let msg = match unregister_model_atomic(&self.xdg, &model_id) {
            Ok(removed) => {
                let _ = DaemonControlClient::new(&self.socket_path)
                    .reload_config()
                    .await;
                Ok(if removed {
                    format!("Unregistered '{model_id}' from models.json (disk weights preserved)")
                } else {
                    format!("Model '{model_id}' was not in models.json")
                })
            }
            Err(err) => Err(err.to_string()),
        };
        let _ = tx.send(TuiEvent::RegistryActionDone(msg));
    }

    /// Pulls a HuggingFace repository in the background and reports progress into `tx`.
    pub(super) fn spawn_pull(
        &self,
        repo_id: String,
        alias: Option<String>,
        tx: UnboundedSender<TuiEvent>,
    ) {
        let (xdg, socket_path) = (self.xdg.clone(), self.socket_path.clone());
        tokio::spawn(async move {
            let tx_prog = tx.clone();
            let args = PullArgs {
                repo_id,
                name: alias,
                hf_endpoint: None,
                modelscope: false,
                no_register: false,
                force: false,
                timeout: 1800,
            };
            let pull_res = tokio::task::spawn_blocking(move || {
                let cb = Arc::new(move |p: &RepoDownloadProgress| {
                    let action = if p.skipped { "skipped" } else { "downloaded" };
                    let mib = (p.bytes as f64) / (1024.0 * 1024.0);
                    let _ = tx_prog.send(TuiEvent::PullProgress(format!(
                        "[{}/{}] {} {} ({mib:.1} MiB)",
                        p.file_index, p.total_files, action, p.filename
                    )));
                });
                run_pull_with_progress(&args, &xdg, Some(cb))
            })
            .await;

            let msg = match pull_res {
                Ok(Ok(report)) => {
                    let _ = DaemonControlClient::new(&socket_path).reload_config().await;
                    Ok(format!(
                        "Pulled '{}' ({} files) and registered as '{}'",
                        report.repo_id,
                        report.files_downloaded.len() + report.files_skipped.len(),
                        report.model_name
                    ))
                }
                Ok(Err(err)) => Err(err.to_string()),
                Err(join_err) => Err(format!("pull worker panicked: {join_err}")),
            };
            let _ = tx.send(TuiEvent::PullFinished(msg));
        });
    }

    /// Writes the rendered Markdown conversation transcript to disk.
    pub(super) fn save_transcript(
        path: Option<PathBuf>,
        markdown: &str,
        tx: &UnboundedSender<TuiEvent>,
    ) {
        let target = path.unwrap_or_else(|| {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            PathBuf::from(format!("xedeek-chat-{ts}.md"))
        });
        let res = std::fs::write(&target, markdown.as_bytes())
            .map(|()| target)
            .map_err(|e| e.to_string());
        let _ = tx.send(TuiEvent::TranscriptSaved(res));
    }
}

/// Atomically persists a validated [`ModelSpec`] into `$XDG_CONFIG_HOME/xedeek/models.json`.
pub(super) fn save_model_spec_atomic(
    xdg: &XdgPaths,
    model_id: &str,
    spec: &ModelSpec,
) -> Result<()> {
    let path = xdg.models_registry_path();
    let mut reg = ModelRegistry::load_or_empty(&path)
        .with_context(|| format!("failed to load {}", path.display()))?;
    reg.insert(model_id.to_owned(), spec.clone())
        .with_context(|| format!("invalid ModelSpec for '{model_id}'"))?;
    reg.save(&path)
        .with_context(|| format!("failed to save {}", path.display()))
}

/// Atomically updates `default_model` in `$XDG_CONFIG_HOME/xedeek/daemon.json`.
pub(super) fn set_default_model_atomic(xdg: &XdgPaths, model_id: &str) -> Result<()> {
    let path = xdg.daemon_config_path();
    let cfg = DaemonConfig::load_or_default(&path)
        .with_context(|| format!("failed to load {}", path.display()))?;
    DaemonConfig {
        default_model: Some(model_id.to_owned()),
        ..cfg
    }
    .save(&path)
    .with_context(|| format!("failed to save {}", path.display()))
}

/// Atomically removes `model_id` from `$XDG_CONFIG_HOME/xedeek/models.json` without touching disk weights.
pub(super) fn unregister_model_atomic(xdg: &XdgPaths, model_id: &str) -> Result<bool> {
    let path = xdg.models_registry_path();
    let mut reg = ModelRegistry::load_or_empty(&path)
        .with_context(|| format!("failed to load {}", path.display()))?;
    let removed = reg.remove(model_id).is_some();
    if removed {
        reg.save(&path)
            .with_context(|| format!("failed to save {}", path.display()))?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_registry_save_default_and_unregister_preserve_disk_weights() {
        let dir = tempfile::tempdir().unwrap();
        let xdg = XdgPaths::resolve_with(
            |key| (key == "HOME").then(|| dir.path().as_os_str().to_os_string()),
            Some(1000),
        );
        let weights_dir = dir.path().join("weights-qwen4");
        std::fs::create_dir_all(&weights_dir).unwrap();

        let mut spec = ModelSpec::new(&weights_dir);
        spec.max_ctx = Some(32_768);
        spec.ple_quant = Some("q8".to_owned());
        spec.spec_enabled = Some(true);
        save_model_spec_atomic(&xdg, "qwen4-35b-a3b", &spec).unwrap();
        assert_eq!(
            ModelRegistry::load(xdg.models_registry_path())
                .unwrap()
                .get("qwen4-35b-a3b"),
            Some(&spec)
        );

        set_default_model_atomic(&xdg, "qwen4-35b-a3b").unwrap();
        assert_eq!(
            DaemonConfig::load(xdg.daemon_config_path())
                .unwrap()
                .default_model
                .as_deref(),
            Some("qwen4-35b-a3b")
        );

        assert!(unregister_model_atomic(&xdg, "qwen4-35b-a3b").unwrap());
        assert!(!ModelRegistry::load(xdg.models_registry_path())
            .unwrap()
            .contains("qwen4-35b-a3b"));
        assert!(weights_dir.is_dir());
    }
}
