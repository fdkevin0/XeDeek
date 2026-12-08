//! Loaded mock-daemon test harness, shared static-reply engine, and SSE decoder for HTTP e2e tests.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec};
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_runtime::telemetry::ModelRuntimeInfo;
use xedeek_server::{
    serve_daemon_tcp, ConfigLoader, DaemonState, GenMetrics, GenerateRequest, InferenceEngine,
    InferenceError, LifecycleProgressEvent, LoadRequest, RunnerBackend, RunnerControl, RunnerExit,
    RunnerSpawnRequest, SessionConfig, SpawnedRunner, TokenBatch,
};

pub struct StaticReplyEngine {
    pub model_name: String,
    pub max_ctx: i32,
    pub tok: Arc<BpeTokenizer>,
    pub reply_text: String,
}

#[async_trait]
impl InferenceEngine for StaticReplyEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let mut ids = self
            .tok
            .encode(&self.reply_text)
            .map_err(|e| InferenceError::Execution(e.to_string()))?;
        if req.eos_id >= 0 {
            ids.push(req.eos_id);
        }
        for &id in &ids {
            let _ = tx.send(TokenBatch::from_tokens(vec![id])).await;
        }
        Ok(GenMetrics {
            generated: ids,
            prefill_ms: 1.0,
            decode_ms: 5.0,
            ..Default::default()
        })
    }
}

struct HoldExitControl {
    exit_tx: Mutex<Option<oneshot::Sender<RunnerExit>>>,
}

#[async_trait]
impl RunnerControl for HoldExitControl {
    async fn enter_idle(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn shutdown(&self, _force: bool) -> Result<(), InferenceError> {
        let _ = self.exit_tx.lock().unwrap().take();
        Ok(())
    }
}

struct StaticRunnerBackend {
    engine: Arc<dyn InferenceEngine>,
    tok: Arc<BpeTokenizer>,
    session_cfg: SessionConfig,
}

#[async_trait]
impl RunnerBackend for StaticRunnerBackend {
    async fn spawn_runner(
        &self,
        _req: RunnerSpawnRequest,
        _progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        let (exit_tx, exit_rx) = oneshot::channel::<RunnerExit>();
        Ok(SpawnedRunner {
            runner_pid: None,
            engine: Arc::clone(&self.engine),
            tokenizer: Arc::clone(&self.tok),
            runtime_info: self.engine.runtime_info(),
            session_cfg: self.session_cfg.clone(),
            load_ms: 1.0,
            exit_rx,
            control: Arc::new(HoldExitControl {
                exit_tx: Mutex::new(Some(exit_tx)),
            }),
        })
    }
}

pub struct LoadedTestServer {
    pub addr: SocketAddr,
    pub state: Arc<DaemonState>,
    server_handle: tokio::task::JoinHandle<std::io::Result<()>>,
    actor_task: tokio::task::JoinHandle<()>,
}

impl LoadedTestServer {
    pub async fn start(
        model_id: &str,
        engine: Arc<dyn InferenceEngine>,
        tok: Arc<BpeTokenizer>,
        session_cfg: SessionConfig,
    ) -> Self {
        let daemon_cfg = DaemonConfig {
            host: "127.0.0.1".into(),
            port: 0,
            max_batch_size: session_cfg.max_batch_size,
            fail_fast_on_full: session_cfg.fail_fast_on_full,
            ..DaemonConfig::default()
        };
        let mut reg = ModelRegistry::new();
        reg.insert(model_id, ModelSpec::new("mock-model")).unwrap();
        let loader: ConfigLoader = {
            let (d, r) = (daemon_cfg.clone(), reg.clone());
            Arc::new(move || Ok((d.clone(), r.clone())))
        };
        let backend = Arc::new(StaticRunnerBackend {
            engine,
            tok,
            session_cfg,
        });
        let (state, actor_task) = DaemonState::start(daemon_cfg, reg, backend, loader);
        let (tx, _rx) = mpsc::channel(8);
        state
            .lifecycle()
            .load(
                LoadRequest {
                    model_id: model_id.into(),
                    ..LoadRequest::default()
                },
                tx,
            )
            .await
            .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(serve_daemon_tcp(listener, Arc::clone(&state)));
        Self {
            addr,
            state,
            server_handle,
            actor_task,
        }
    }

    pub async fn shutdown(self) {
        self.state.trigger_shutdown();
        self.server_handle.await.unwrap().unwrap();
        self.actor_task.await.unwrap();
    }
}

pub struct ParsedSse {
    pub chunks: Vec<Value>,
    pub saw_done: bool,
}

impl ParsedSse {
    pub fn parse(body: &str) -> Self {
        let mut chunks = Vec::new();
        let mut saw_done = false;
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            chunks.push(serde_json::from_str(data).expect("parse SSE JSON chunk"));
        }
        Self { chunks, saw_done }
    }

    pub fn collect_chat_deltas(&self) -> (String, String, Vec<Value>, Option<String>) {
        let (mut reasoning, mut content, mut tool_calls, mut finish_reason) =
            (String::new(), String::new(), Vec::new(), None);
        for chunk in &self.chunks {
            if let Some(c0) = chunk["choices"].get(0) {
                if let Some(fr) = c0.get("finish_reason").and_then(Value::as_str) {
                    finish_reason = Some(fr.to_owned());
                }
                if let Some(delta) = c0.get("delta") {
                    if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                        reasoning.push_str(r);
                    }
                    if let Some(c) = delta.get("content").and_then(Value::as_str) {
                        content.push_str(c);
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        tool_calls.extend(tcs.iter().cloned());
                    }
                }
            }
        }
        (reasoning, content, tool_calls, finish_reason)
    }
}
