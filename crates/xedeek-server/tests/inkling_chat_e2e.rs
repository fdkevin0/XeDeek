//! End-to-end HTTP + SSE verification for Inkling-2-Mini native chat protocol
//! (`<|message_*|>`, `<|content_thinking|>`, `<|content_text|>`,
//! `<|content_invoke_tool_json|>`, `<|end_message|>`, `<|content_model_end_sampling|>`).

use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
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

struct HoldExitControl {
    _exit_tx: std::sync::Mutex<Option<oneshot::Sender<RunnerExit>>>,
}

#[async_trait]
impl RunnerControl for HoldExitControl {
    async fn enter_idle(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn shutdown(&self, _force: bool) -> Result<(), InferenceError> {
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
                _exit_tx: std::sync::Mutex::new(Some(exit_tx)),
            }),
        })
    }
}

struct InklingMockEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
}

#[async_trait]
impl InferenceEngine for InklingMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "inkling-2-mini".into(),
            max_ctx: 4096,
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
            let _ = tx
                .send(TokenBatch {
                    tokens: vec![id],
                    logprobs: Vec::new(),
                })
                .await;
        }
        Ok(GenMetrics {
            generated: ids,
            prefill_ms: 1.0,
            decode_ms: 5.0,
            ..Default::default()
        })
    }
}

fn make_inkling_test_tokenizer() -> Arc<BpeTokenizer> {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        let cp = match b {
            33..=126 | 161..=172 | 174..=255 => u32::from(b),
            _ => {
                let mut extra = 0u32;
                for v in 0..b {
                    if !matches!(v, 33..=126 | 161..=172 | 174..=255) {
                        extra += 1;
                    }
                }
                256 + extra
            }
        };
        vocab.insert(char::from_u32(cp).unwrap().to_string(), json!(b));
    }
    Arc::new(
        BpeTokenizer::from_json_value(json!({
            "model": { "type": "BPE", "vocab": vocab, "merges": [] },
            "added_tokens": [
                {"id": 199999, "content": "<|endoftext|>", "special": true},
                {"id": 200000, "content": "<|message_user|>", "special": true},
                {"id": 200001, "content": "<|message_model|>", "special": true},
                {"id": 200002, "content": "<|message_system|>", "special": true},
                {"id": 200003, "content": "<|message_tool|>", "special": true},
                {"id": 200004, "content": "<|content_text|>", "special": true},
                {"id": 200006, "content": "<|content_model_end_sampling|>", "special": true},
                {"id": 200008, "content": "<|content_thinking|>", "special": true},
                {"id": 200010, "content": "<|end_message|>", "special": true},
                {"id": 200024, "content": "<|content_xml|>", "special": true},
                {"id": 200049, "content": "<|content_invoke_tool_json|>", "special": true}
            ]
        }))
        .expect("build inkling test tokenizer"),
    )
}

async fn post_json(addr: SocketAddr, body: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    let text = String::from_utf8(buf).unwrap();
    let (head, resp_body) = text.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head.to_owned(), resp_body.to_owned())
}

fn decode_chunked_if_needed(headers: &str, raw_body: &str) -> String {
    if !headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        return raw_body.to_owned();
    }
    let mut out = String::new();
    let mut rest = raw_body;
    while let Some((size_hex, tail)) = rest.split_once("\r\n") {
        let Ok(len) = usize::from_str_radix(size_hex.trim(), 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        if tail.len() < len {
            out.push_str(tail);
            break;
        }
        out.push_str(&tail[..len]);
        rest = tail[len..].strip_prefix("\r\n").unwrap_or(&tail[len..]);
    }
    out
}

fn collect_sse_chat_summary(sse_body: &str) -> (String, String, Option<String>, Option<String>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_name = None;
    let mut finish_reason = None;
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        if let Some(c0) = chunk["choices"].get(0) {
            if let Some(r) = c0["delta"]["reasoning_content"].as_str() {
                reasoning.push_str(r);
            }
            if let Some(c) = c0["delta"]["content"].as_str() {
                content.push_str(c);
            }
            if let Some(n) = c0["delta"]["tool_calls"][0]["function"]["name"].as_str() {
                tool_name = Some(n.to_owned());
            }
            if let Some(fr) = c0["finish_reason"].as_str() {
                finish_reason = Some(fr.to_owned());
            }
        }
    }
    (reasoning, content, tool_name, finish_reason)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inkling_native_chat_reasoning_and_tool_calls_http_and_sse() {
    let tok = make_inkling_test_tokenizer();
    assert_eq!(tok.eos_token_id(), 200_006);

    let engine: Arc<dyn InferenceEngine> = Arc::new(InklingMockEngine {
        tok: Arc::clone(&tok),
        reply_text: "<|message_model|><|content_thinking|>step1<|end_message|><|message_model|>lookup_vault<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"key\":\"v1\"}}<|end_message|>".into(),
    });
    let daemon_cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        ..DaemonConfig::default()
    };
    let mut reg = ModelRegistry::new();
    reg.insert("inkling-2-mini", ModelSpec::new("inkling-2-mini"))
        .unwrap();
    let loader: ConfigLoader = {
        let d = daemon_cfg.clone();
        let r = reg.clone();
        Arc::new(move || Ok((d.clone(), r.clone())))
    };
    let backend = Arc::new(StaticRunnerBackend {
        engine,
        tok,
        session_cfg: SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    });
    let (state, actor_task) = DaemonState::start(daemon_cfg, reg, backend, loader);
    let (ptx, _prx) = mpsc::channel(8);
    state
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "inkling-2-mini".into(),
                ..LoadRequest::default()
            },
            ptx,
        )
        .await
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(serve_daemon_tcp(listener, Arc::clone(&state)));

    let req = json!({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": "Lookup v1"}],
        "tools": [{"type": "function", "function": {"name": "lookup_vault"}}],
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": false
    })
    .to_string();
    let (st, _, body) = post_json(addr, &req).await;
    assert_eq!(st, 200);
    let j: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(j["choices"][0]["message"]["reasoning_content"], "step1");
    assert_eq!(j["choices"][0]["message"]["content"], Value::Null);
    assert_eq!(
        j["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "lookup_vault"
    );
    assert_eq!(
        j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"key\":\"v1\"}"
    );

    let sse_req = json!({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": "Lookup v1"}],
        "tools": [{"type": "function", "function": {"name": "lookup_vault"}}],
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": true
    })
    .to_string();
    let (st_s, hdr_s, raw_s) = post_json(addr, &sse_req).await;
    assert_eq!(st_s, 200);
    let sse_body = decode_chunked_if_needed(&hdr_s, &raw_s);
    let (sse_reasoning, sse_content, sse_tool_name, sse_finish) =
        collect_sse_chat_summary(&sse_body);
    assert_eq!(sse_reasoning, "step1");
    assert_eq!(sse_content, "");
    assert_eq!(sse_tool_name.as_deref(), Some("lookup_vault"));
    assert_eq!(sse_finish.as_deref(), Some("tool_calls"));

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}
