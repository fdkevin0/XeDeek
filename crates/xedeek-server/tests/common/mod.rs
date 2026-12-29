//! Shared tokenizer, loopback TCP/UDS HTTP, SSE, and assertion helpers for `xedeek-server` tests.
#![allow(
    dead_code,
    reason = "shared across xedeek-server integration test binaries"
)]

pub mod stub;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use axum::body::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::mpsc;
use xedeek_core::ModelRegistry;
use xedeek_frontend::tokenizer::ModelTokenizer;
use xedeek_model_io::build_byte_level_vocab;
use xedeek_runtime::telemetry::{DaemonLifecycleSnapshot, DaemonStateKind};
use xedeek_server::DaemonConfig;
use xedeek_server::{
    ConfigLoader, DaemonState, LifecycleProgressEvent, LoadRequest, RunnerBackend,
};

pub fn plain_tokenizer() -> Arc<ModelTokenizer> {
    make_test_tokenizer(&[], &Value::Null)
}

pub fn harmony_tokenizer() -> Arc<ModelTokenizer> {
    make_test_tokenizer(
        &[
            ("<|startoftext|>", 199_998, true),
            ("<|endoftext|>", 199_999, true),
            ("<|return|>", 200_002, true),
            ("<|constrain|>", 200_003, true),
            ("<|channel|>", 200_005, true),
            ("<|start|>", 200_006, true),
            ("<|end|>", 200_007, true),
            ("<|message|>", 200_008, true),
            ("<|call|>", 200_012, true),
        ],
        &json!({"eos_token":"<|return|>"}),
    )
}

pub fn inkling_tokenizer() -> Arc<ModelTokenizer> {
    make_test_tokenizer(
        &[
            ("<|endoftext|>", 199_999, true),
            ("<|message_user|>", 200_000, true),
            ("<|message_model|>", 200_001, true),
            ("<|message_system|>", 200_002, true),
            ("<|message_tool|>", 200_003, true),
            ("<|content_text|>", 200_004, true),
            ("<|content_model_end_sampling|>", 200_006, true),
            ("<|content_thinking|>", 200_008, true),
            ("<|end_message|>", 200_010, true),
            ("<|content_xml|>", 200_024, true),
            ("<|content_invoke_tool_json|>", 200_049, true),
        ],
        &json!({"eos_token":"<|content_model_end_sampling|>","chat_template":"{% for m in messages %}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{% endfor %}"}),
    )
}

pub fn qwen_tokenizer() -> Arc<ModelTokenizer> {
    make_test_tokenizer(
        &[
            ("<|endoftext|>", 300, true),
            ("<|im_start|>", 301, true),
            ("<|im_end|>", 302, true),
            ("<think>", 303, false),
            ("</think>", 304, false),
        ],
        &json!({"eos_token":"<|im_end|>","chat_template":include_str!("../../../xedeek-cli/src/engine/mock.jinja")}),
    )
}

pub fn qwen4_tokenizer() -> Arc<ModelTokenizer> {
    make_test_tokenizer(
        &[
            ("<|im_start|>", 301, true),
            ("<|im_end|>", 302, true),
            ("<think>", 303, true),
            ("</think>", 304, true),
            ("<tool_call>", 305, true),
            ("</tool_call>", 306, true),
        ],
        &json!({"tokenizer_class":"Qwen4Tokenizer","eos_token":"<|im_end|>"}),
    )
}

pub fn qwen4_vision_tokenizer() -> Arc<ModelTokenizer> {
    make_test_tokenizer(
        &[
            ("<|im_start|>", 301, true),
            ("<|im_end|>", 302, true),
            ("<think>", 303, true),
            ("</think>", 304, true),
            ("<tool_call>", 305, true),
            ("</tool_call>", 306, true),
            ("<|vision_start|>", 307, true),
            ("<|image_pad|>", 308, true),
            ("<|vision_end|>", 309, true),
        ],
        &json!({"tokenizer_class":"Qwen4Tokenizer","eos_token":"<|im_end|>"}),
    )
}
fn make_test_tokenizer(specs: &[(&str, u32, bool)], metadata: &Value) -> Arc<ModelTokenizer> {
    let added: Vec<Value> = specs
        .iter()
        .map(|&(c, id, sp)| json!({"id": id, "content": c, "special": sp}))
        .collect();
    Arc::new(
        ModelTokenizer::with_metadata(json!({
            "version": "2.0", "model": { "type": "BPE", "byte_level": true, "vocab": build_byte_level_vocab(), "merges": [] },
            "added_tokens": added
        }),metadata,None)
        .expect("build test tokenizer"),
    )
}

pub struct HttpReply {
    pub status: u16,
    pub headers: HashMap<String, String>,
    pub body: String,
}

impl HttpReply {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("parse response JSON")
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }

    pub fn ok_json(&self) -> Value {
        assert_eq!(self.status, 200, "body: {}", self.body);
        self.json()
    }
}

pub async fn http_io_with_headers<S>(
    stream: S,
    method: &str,
    path: &str,
    body: Option<&str>,
    extra_headers: &[(&str, &str)],
) -> HttpReply
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream)).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = body.map_or_else(Bytes::new, |s| Bytes::from(s.to_owned()));
    let mut b = Request::builder()
        .method(method)
        .uri(format!("http://localhost{path}"))
        .header("host", "localhost");
    if body.is_some() {
        b = b.header("content-type", "application/json");
    }
    for &(name, value) in extra_headers {
        b = b.header(name, value);
    }
    let resp = sender
        .send_request(b.body(Full::new(payload)).unwrap())
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let headers = resp
        .headers()
        .iter()
        .filter_map(|(k, v)| Some((k.as_str().to_ascii_lowercase(), v.to_str().ok()?.to_owned())))
        .collect();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    HttpReply {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

pub async fn http_io<S>(stream: S, method: &str, path: &str, body: Option<&str>) -> HttpReply
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    http_io_with_headers(stream, method, path, body, &[]).await
}

pub async fn http_tcp(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> HttpReply {
    http_io(TcpStream::connect(addr).await.unwrap(), method, path, body).await
}

pub async fn http_tcp_with_headers(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    extra_headers: &[(&str, &str)],
) -> HttpReply {
    http_io_with_headers(
        TcpStream::connect(addr).await.unwrap(),
        method,
        path,
        body,
        extra_headers,
    )
    .await
}

pub async fn http_uds(sock: &Path, method: &str, path: &str, body: Option<&str>) -> HttpReply {
    let stream = loop {
        match UnixStream::connect(sock).await {
            Ok(s) => break s,
            Err(_) => tokio::task::yield_now().await,
        }
    };
    http_io(stream, method, path, body).await
}

pub fn assert_json_subset(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(act), Value::Object(exp)) => {
            for (k, v) in exp {
                assert_json_subset(act.get(k).expect(k), v);
            }
        }
        (Value::Array(act), Value::Array(exp)) => {
            assert!(act.len() >= exp.len());
            for (a, e) in act.iter().zip(exp) {
                assert_json_subset(a, e);
            }
        }
        _ => assert_eq!(actual, expected),
    }
}

pub fn static_config_loader(cfg: DaemonConfig, reg: ModelRegistry) -> ConfigLoader {
    Arc::new(move || Ok((cfg.clone(), reg.clone())))
}

pub fn load_req(model_id: &str) -> LoadRequest {
    LoadRequest {
        model_id: model_id.into(),
        ..LoadRequest::default()
    }
}

pub fn start_daemon(
    cfg: DaemonConfig,
    reg: ModelRegistry,
    backend: Arc<dyn RunnerBackend>,
) -> (Arc<DaemonState>, tokio::task::JoinHandle<()>) {
    let loader = static_config_loader(cfg.clone(), reg.clone());
    DaemonState::start(cfg, reg, backend, loader)
}

pub async fn collect_progress(mut rx: mpsc::Receiver<LifecycleProgressEvent>) -> Vec<String> {
    let mut stages = Vec::new();
    while let Some(ev) = rx.recv().await {
        stages.push(ev.stage);
    }
    stages
}

pub async fn load_ok(
    daemon: &DaemonState,
    model_id: &str,
) -> (DaemonLifecycleSnapshot, Vec<String>) {
    let (tx, rx) = mpsc::channel(16);
    let snap = daemon
        .lifecycle()
        .load(load_req(model_id), tx)
        .await
        .unwrap();
    (snap, collect_progress(rx).await)
}

pub async fn wait_for_state(state: &DaemonState, expected: DaemonStateKind) {
    while state.lifecycle_snapshot().state != expected {
        tokio::task::yield_now().await;
    }
}

pub struct ParsedSse {
    pub chunks: Vec<Value>,
    pub saw_done: bool,
}

impl ParsedSse {
    pub fn parse(body: &str) -> Self {
        let (mut chunks, mut saw_done) = (Vec::new(), false);
        for line in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            if line == "[DONE]" {
                saw_done = true;
            } else {
                chunks.push(serde_json::from_str(line).expect("parse SSE JSON"));
            }
        }
        Self { chunks, saw_done }
    }

    pub fn collect_chat_deltas(&self) -> (String, String, Vec<Value>, Option<String>) {
        let (mut reasoning, mut content, mut tool_calls, mut finish) =
            (String::new(), String::new(), Vec::new(), None);
        for c in &self.chunks {
            let Some(c0) = c["choices"].get(0) else {
                continue;
            };
            if let Some(fr) = c0["finish_reason"].as_str() {
                finish = Some(fr.to_owned());
            }
            if let Some(r) = c0["delta"]["reasoning_content"].as_str() {
                reasoning.push_str(r);
            }
            if let Some(s) = c0["delta"]["content"].as_str() {
                content.push_str(s);
            }
            if let Some(tcs) = c0["delta"]["tool_calls"].as_array() {
                tool_calls.extend(tcs.iter().cloned());
            }
        }
        (reasoning, content, tool_calls, finish)
    }
}
