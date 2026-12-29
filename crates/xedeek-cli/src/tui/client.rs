//! Async HTTP/UDS bridge for `xedeek tui`, built on [`HttpDaemonClient`].

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use xedeek_server::DaemonConfig;
use xedeek_sys::XdgPaths;

use crate::client::{DaemonControlClient, HttpDaemonClient, SseDelta};

use super::state::{ChatRole, ChatSubmitPayload, TelemetrySnapshot, TuiEvent, TurnStats};

#[derive(Debug, Clone)]
pub(super) struct TuiClient {
    pub(super) base_url: String,
    http: HttpDaemonClient,
    socket_path: PathBuf,
}

impl TuiClient {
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
        })
    }

    /// Queries daemon UDS status + HTTP `/api/metrics`.
    pub(super) async fn poll_telemetry(&self) -> TelemetrySnapshot {
        let mut snap = TelemetrySnapshot::default();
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
        snap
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
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                json!({ "role": role_str, "content": content })
            })
            .collect();

        let body_map = Map::from_iter([
            ("model".to_owned(), json!(payload.model)),
            ("messages".to_owned(), Value::Array(messages)),
            ("stream".to_owned(), json!(true)),
            (
                "stream_options".to_owned(),
                json!({ "include_usage": true }),
            ),
            (
                "chat_template_kwargs".to_owned(),
                json!({ "enable_thinking": payload.enable_thinking }),
            ),
        ]);
        let summary = self
            .http
            .post_chat_raw(&body_map, true, Some(&cancel), |delta| {
                let ev = match delta {
                    SseDelta::Reasoning(r) => TuiEvent::StreamReasoning(r.to_owned()),
                    SseDelta::Content(c) => TuiEvent::StreamContent(c.to_owned()),
                };
                let _ = tx.send(ev);
            })
            .await?;

        let completion_tokens = summary
            .completion_tokens
            .unwrap_or(summary.sse_token_chunks as u64);
        let decode_tok_s = summary
            .timings
            .as_ref()
            .and_then(|t| t["predicted_per_second"].as_f64())
            .filter(|&v| v.is_finite() && v > 0.0)
            .or_else(|| {
                let decode_ms: f64 = summary.itl_ms.iter().sum();
                (decode_ms > 0.0 && completion_tokens > 1)
                    .then(|| (completion_tokens - 1) as f64 / (decode_ms / 1000.0))
            });

        let _ = tx.send(TuiEvent::StreamFinished(TurnStats {
            ttft_ms: summary.ttft_ms,
            decode_tok_s,
            completion_tokens,
            cached_tokens: summary.cached_tokens,
            cancelled: summary.cancelled,
        }));
        Ok(())
    }
}
