//! End-to-end HTTP + SSE verification for OpenAI Harmony (`gpt-oss`) chat protocol
//! (`<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|call|>`, `<|return|>`).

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

struct HarmonyMockEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
}

#[async_trait]
impl InferenceEngine for HarmonyMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "gpt-oss-20b".into(),
            max_ctx: 16_384,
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

fn make_harmony_test_tokenizer() -> Arc<BpeTokenizer> {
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
                {"id": 199998, "content": "<|startoftext|>", "special": true},
                {"id": 199999, "content": "<|endoftext|>", "special": true},
                {"id": 200002, "content": "<|return|>", "special": true},
                {"id": 200003, "content": "<|constrain|>", "special": true},
                {"id": 200005, "content": "<|channel|>", "special": true},
                {"id": 200006, "content": "<|start|>", "special": true},
                {"id": 200007, "content": "<|end|>", "special": true},
                {"id": 200008, "content": "<|message|>", "special": true},
                {"id": 200012, "content": "<|call|>", "special": true}
            ]
        }))
        .expect("build harmony test tokenizer"),
    )
}

async fn post_json(addr: SocketAddr, body: &str) -> (u16, String) {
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
    (status, resp_body.to_owned())
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while !rest.is_empty() {
        let Some((len_hex, tail)) = rest.split_once("\r\n") else {
            out.push_str(rest);
            break;
        };
        let Ok(len) = usize::from_str_radix(len_hex.trim(), 16) else {
            out.push_str(rest);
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

fn decode_chunked_sse(raw: &str) -> (String, String, Vec<Value>, String) {
    let decoded = decode_chunked_body(raw);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = String::new();
    for line in decoded.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if let Some(choice) = v.get("choices").and_then(|c| c.get(0)) {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                fr.clone_into(&mut finish_reason);
            }
            if let Some(delta) = choice.get("delta") {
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

async fn start_harmony_server(
    reply_text: &str,
) -> (
    SocketAddr,
    tokio::task::JoinHandle<()>,
    tokio::task::JoinHandle<()>,
) {
    let tok = make_harmony_test_tokenizer();
    let engine: Arc<dyn InferenceEngine> = Arc::new(HarmonyMockEngine {
        tok: Arc::clone(&tok),
        reply_text: reply_text.to_owned(),
    });
    let daemon_cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        ..DaemonConfig::default()
    };
    let mut reg = ModelRegistry::new();
    reg.insert("gpt-oss-20b", ModelSpec::new("gpt-oss-20b"))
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
            max_ctx: 16_384,
            ..Default::default()
        },
    });
    let (state, actor_task) = DaemonState::start(daemon_cfg, reg, backend, loader);
    let (ptx, _prx) = mpsc::channel(8);
    state
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "gpt-oss-20b".into(),
                ..LoadRequest::default()
            },
            ptx,
        )
        .await
        .expect("load harmony mock");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = serve_daemon_tcp(listener, Arc::clone(&state)).await;
    });
    (addr, handle, actor_task)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn harmony_chat_reasoning_and_tool_calls_http_and_sse() {
    // 1. Reasoning + final answer (non-streaming and SSE).
    let (addr1, h1, a1) = start_harmony_server(
        "<|channel|>analysis<|message|>Plan step.<|end|><|start|>assistant<|channel|>final<|message|>Hello!",
    )
    .await;

    let req_body = json!({
        "model": "gpt-oss-20b",
        "messages": [{"role": "user", "content": "Say hi"}],
        "stream": false
    })
    .to_string();
    let (status, resp_body) = post_json(addr1, &req_body).await;
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&resp_body).unwrap();
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"],
        "Plan step."
    );
    assert_eq!(v["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");

    let sse_req = json!({
        "model": "gpt-oss-20b",
        "messages": [{"role": "user", "content": "Say hi"}],
        "stream": true
    })
    .to_string();
    let (sse_status, sse_body) = post_json(addr1, &sse_req).await;
    assert_eq!(sse_status, 200);
    let (sr, sc, stc, sfr) = decode_chunked_sse(&sse_body);
    assert_eq!(sr, "Plan step.");
    assert_eq!(sc, "Hello!");
    assert_eq!(stc.len(), 0);
    assert_eq!(sfr, "stop");
    h1.abort();
    a1.abort();

    // 2. Reasoning + tool call stopped automatically by `<|call|>` -> finish_reason == "tool_calls".
    let (addr2, h2, a2) = start_harmony_server(
        "<|channel|>analysis<|message|>Check weather.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Tokyo\"}<|call|>TRAILING",
    )
    .await;
    let tool_req = json!({
        "model": "gpt-oss-20b",
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "stream": false
    })
    .to_string();
    let (t_status, t_body) = post_json(addr2, &tool_req).await;
    assert_eq!(t_status, 200);
    let tv: Value = serde_json::from_str(&t_body).unwrap();
    assert_eq!(tv["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        tv["choices"][0]["message"]["reasoning_content"],
        "Check weather."
    );
    assert_eq!(
        tv["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        tv["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Tokyo\"}"
    );

    let tool_sse_req = json!({
        "model": "gpt-oss-20b",
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "stream": true
    })
    .to_string();
    let (ts_status, ts_body) = post_json(addr2, &tool_sse_req).await;
    assert_eq!(ts_status, 200);
    let (tsr, _tsc, tstc, tsfr) = decode_chunked_sse(&ts_body);
    assert_eq!(tsr, "Check weather.");
    assert_eq!(tsfr, "tool_calls");
    assert_eq!(tstc.len(), 1);
    assert_eq!(tstc[0]["function"]["name"], "get_weather");
    assert_eq!(tstc[0]["function"]["arguments"], "{\"city\":\"Tokyo\"}");
    h2.abort();
    a2.abort();
}
