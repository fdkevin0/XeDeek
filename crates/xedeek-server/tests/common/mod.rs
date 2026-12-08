//! Shared byte-level tokenizer and loopback TCP/UDS HTTP helpers for `xedeek-server` integration tests.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use xedeek_hf::tokenizer::BpeTokenizer;

fn byte_level_vocab() -> Map<String, Value> {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        let cp = match b {
            33..=126 | 161..=172 | 174..=255 => u32::from(b),
            _ => {
                let extra = (0..b)
                    .filter(|v| !matches!(v, 33..=126 | 161..=172 | 174..=255))
                    .count() as u32;
                256 + extra
            }
        };
        vocab.insert(
            char::from_u32(cp).expect("valid unicode").to_string(),
            json!(b),
        );
    }
    vocab
}

pub fn make_test_tokenizer(style: &str) -> Arc<BpeTokenizer> {
    let added = match style {
        "harmony" => json!([
            {"id": 199998, "content": "<|startoftext|>", "special": true},
            {"id": 199999, "content": "<|endoftext|>", "special": true},
            {"id": 200002, "content": "<|return|>", "special": true},
            {"id": 200003, "content": "<|constrain|>", "special": true},
            {"id": 200005, "content": "<|channel|>", "special": true},
            {"id": 200006, "content": "<|start|>", "special": true},
            {"id": 200007, "content": "<|end|>", "special": true},
            {"id": 200008, "content": "<|message|>", "special": true},
            {"id": 200012, "content": "<|call|>", "special": true}
        ]),
        "inkling" => json!([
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
        ]),
        _ => json!([
            {"id": 300, "content": "<|endoftext|>", "special": true},
            {"id": 301, "content": "<|im_start|>", "special": true},
            {"id": 302, "content": "<|im_end|>", "special": true},
            {"id": 303, "content": "<think>", "special": false},
            {"id": 304, "content": "</think>", "special": false}
        ]),
    };
    Arc::new(
        BpeTokenizer::from_json_value(json!({
            "model": { "type": "BPE", "vocab": byte_level_vocab(), "merges": [] },
            "added_tokens": added
        }))
        .expect("build test tokenizer"),
    )
}

pub struct HttpReply {
    pub status: u16,
    pub headers: std::collections::HashMap<String, String>,
    pub body: String,
}

impl HttpReply {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("parse response JSON")
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

pub async fn http_io<S>(stream: S, method: &str, path: &str, body: Option<&str>) -> HttpReply
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
        .await
        .expect("http handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = body.map_or_else(Bytes::new, |s| Bytes::from(s.to_owned()));
    let mut builder = Request::builder()
        .method(method)
        .uri(format!("http://localhost{path}"))
        .header("host", "localhost");
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    let resp = sender
        .send_request(builder.body(Full::new(payload)).expect("build req"))
        .await
        .expect("send req");
    let status = resp.status().as_u16();
    let headers = resp
        .headers()
        .iter()
        .filter_map(|(k, v)| Some((k.as_str().to_ascii_lowercase(), v.to_str().ok()?.to_owned())))
        .collect();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    HttpReply {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

pub async fn http_tcp(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> HttpReply {
    let stream = TcpStream::connect(addr).await.expect("connect tcp");
    http_io(stream, method, path, body).await
}
