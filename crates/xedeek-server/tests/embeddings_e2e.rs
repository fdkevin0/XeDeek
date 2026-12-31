//! Offline E2E tests for `POST /v1/embeddings`, multi-model routing isolation,
//! standalone embedding-only mode, base64 encoding, MRL dimensions, and API key auth.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use base64::Engine as _;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use xedeek_core::ModelRegistry;
use xedeek_frontend::tokenizer::{build_byte_level_vocab, ModelTokenizer};
use xedeek_server::{
    build_daemon_router_with_auth, CorsPolicy, DaemonConfig, EmbeddingEngine, EmbeddingModelInfo,
    EmbeddingRequest, EmbeddingResponse, EmbeddingSession, InferenceEngine, InferenceError,
    SessionConfig,
};

use common::stub::{LoadedTestServer, ScriptedBackend, StubEngine};
use common::{http_tcp, http_tcp_with_headers, qwen_tokenizer, start_daemon};

struct RecordingEmbedEngine {
    info: EmbeddingModelInfo,
    calls: AtomicUsize,
    last_req: Mutex<Option<EmbeddingRequest>>,
}

impl RecordingEmbedEngine {
    fn new(model_id: &str, hidden_size: usize, max_ctx: usize) -> Self {
        Self {
            info: EmbeddingModelInfo {
                model_id: model_id.to_owned(),
                hidden_size,
                max_ctx,
                weight_precision: "F32_SGEMM".into(),
                vram_used_bytes: 0,
            },
            calls: AtomicUsize::new(0),
            last_req: Mutex::new(None),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn last_request(&self) -> Option<EmbeddingRequest> {
        self.last_req.lock().unwrap().clone()
    }
}

fn l2_normalize_truncated(raw: &[f32], dimensions: Option<usize>) -> Vec<f32> {
    let dim = dimensions.unwrap_or(raw.len());
    let mut out = raw[..dim].to_vec();
    let norm = out
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for v in &mut out {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
    out
}

#[async_trait]
impl EmbeddingEngine for RecordingEmbedEngine {
    fn info(&self) -> EmbeddingModelInfo {
        self.info.clone()
    }

    async fn embed(&self, req: EmbeddingRequest) -> Result<EmbeddingResponse, InferenceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.last_req.lock().unwrap() = Some(req.clone());
        let mut embeddings = Vec::with_capacity(req.token_ids.len());
        let mut prompt_tokens = 0usize;
        for seq in &req.token_ids {
            if seq.len() > self.info.max_ctx {
                return Err(InferenceError::InvalidRequest(
                    "sequence exceeds max_ctx".into(),
                ));
            }
            prompt_tokens += seq.len();
            let last = *seq.last().unwrap_or(&0) as f32;
            let raw: Vec<f32> = (0..self.info.hidden_size)
                .map(|i| (i as f32 + 1.0) + last * 0.01)
                .collect();
            embeddings.push(l2_normalize_truncated(&raw, req.dimensions));
        }
        Ok(EmbeddingResponse {
            embeddings,
            prompt_tokens,
        })
    }
}

fn qwen3_embed_tokenizer() -> Arc<ModelTokenizer> {
    let spec = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 300, "content": "<|endoftext|>", "special": true}
        ],
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}
            ],
            "special_tokens": {
                "<|endoftext|>": {
                    "id": "<|endoftext|>",
                    "ids": [300],
                    "tokens": ["<|endoftext|>"]
                }
            }
        },
        "model": {
            "type": "BPE",
            "byte_level": true,
            "vocab": build_byte_level_vocab(),
            "merges": []
        }
    });
    Arc::new(ModelTokenizer::from_json_value(spec).unwrap())
}

fn decode_b64_f32(b64: &str) -> Vec<f32> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn assert_unit_norm(v: &[f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");
}

fn extract_f32_vec(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

async fn assert_embed_err(addr: std::net::SocketAddr, body: &str, status: u16, code: Option<&str>) {
    let r = http_tcp(addr, "POST", "/v1/embeddings", Some(body)).await;
    assert_eq!(r.status, status);
    if let Some(c) = code {
        assert_eq!(r.json()["error"]["code"], c);
    }
}

#[tokio::test]
async fn embeddings_openai_contract_all_input_shapes_base64_and_mrl_dimensions() {
    let chat_engine = Arc::new(StubEngine::text(qwen_tokenizer(), "chat-gpu", "hello"));
    let srv = LoadedTestServer::start(
        "chat-gpu",
        Arc::clone(&chat_engine) as Arc<dyn InferenceEngine>,
        qwen_tokenizer(),
        SessionConfig::default(),
    )
    .await;
    let embed_engine = Arc::new(RecordingEmbedEngine::new("qwen3-embed-0.6b", 8, 16));
    srv.state.register_embedding_model(Arc::new(
        EmbeddingSession::new(
            "qwen3-embed-0.6b",
            Arc::clone(&embed_engine) as Arc<dyn EmbeddingEngine>,
            qwen3_embed_tokenizer(),
        )
        .with_aliases(vec!["embed-alias".into()]),
    ));

    // 1. Single string input (verifies TemplateProcessing appends <|endoftext|> = 300).
    let r1 = http_tcp(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"qwen3-embed-0.6b","input":"hi"}"#),
    )
    .await
    .ok_json();
    assert_eq!(r1["object"], "list");
    assert_eq!(r1["model"], "qwen3-embed-0.6b");
    assert_eq!(r1["data"][0]["object"], "embedding");
    assert_eq!(r1["data"][0]["index"], 0);
    assert_eq!(r1["usage"]["prompt_tokens"], 3);
    assert_eq!(r1["usage"]["total_tokens"], 3);
    let v1 = extract_f32_vec(&r1["data"][0]["embedding"]);
    assert_eq!(v1.len(), 8);
    assert_unit_norm(&v1);
    assert_eq!(
        embed_engine.last_request().unwrap().token_ids[0].last(),
        Some(&300)
    );

    // 2. String batch + MRL dimensions + base64 encoding + alias routing.
    let r2 = http_tcp(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"embed-alias","input":["a","bc"],"dimensions":4,"encoding_format":"base64"}"#),
    )
    .await
    .ok_json();
    assert_eq!(r2["model"], "qwen3-embed-0.6b");
    assert_eq!(r2["usage"]["prompt_tokens"], 5);
    let b0 = decode_b64_f32(r2["data"][0]["embedding"].as_str().unwrap());
    let b1 = decode_b64_f32(r2["data"][1]["embedding"].as_str().unwrap());
    assert_eq!((b0.len(), b1.len()), (4, 4));
    assert_unit_norm(&b0);
    assert_unit_norm(&b1);

    // 3. Token ID array & batch of token ID arrays (passed through verbatim without EOS mutation).
    let r3 = http_tcp(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"qwen3-embed-0.6b","input":[10,20,30]}"#),
    )
    .await
    .ok_json();
    assert_eq!(r3["usage"]["prompt_tokens"], 3);
    assert_eq!(
        embed_engine.last_request().unwrap().token_ids,
        vec![vec![10, 20, 30]]
    );

    let r4 = http_tcp(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"qwen3-embed-0.6b","input":[[1,2],[3,4,5]]}"#),
    )
    .await
    .ok_json();
    assert_eq!(r4["usage"]["prompt_tokens"], 5);
    assert_eq!(r4["data"].as_array().unwrap().len(), 2);

    // 4. Error handling: invalid dimensions (> hidden_size or 0), empty input, bad encoding_format.
    assert_embed_err(
        srv.addr,
        r#"{"model":"qwen3-embed-0.6b","input":"hi","dimensions":9}"#,
        400,
        Some("invalid_dimensions"),
    )
    .await;
    assert_embed_err(
        srv.addr,
        r#"{"model":"qwen3-embed-0.6b","input":[]}"#,
        400,
        None,
    )
    .await;
    assert_embed_err(
        srv.addr,
        r#"{"model":"qwen3-embed-0.6b","input":"hi","encoding_format":"int8"}"#,
        400,
        None,
    )
    .await;

    // GPU chat engine was NEVER invoked by any /v1/embeddings call.
    assert_eq!(chat_engine.recorded.lock().unwrap().len(), 0);
    assert_eq!(embed_engine.call_count(), 4);
    srv.shutdown().await;
}

#[tokio::test]
async fn multi_model_routing_isolates_chat_and_cpu_embeddings_and_honors_auth() {
    let chat_engine = Arc::new(StubEngine::text(qwen_tokenizer(), "chat-gpu", "ok"));
    let srv = LoadedTestServer::start_with_api_key(
        "chat-gpu",
        Arc::clone(&chat_engine) as Arc<dyn InferenceEngine>,
        qwen_tokenizer(),
        SessionConfig::default(),
        Some("embed-secret-key"),
    )
    .await;
    let embed_engine = Arc::new(RecordingEmbedEngine::new("cpu-embed", 16, 64));
    srv.state
        .register_embedding_model(Arc::new(EmbeddingSession::new(
            "cpu-embed",
            Arc::clone(&embed_engine) as Arc<dyn EmbeddingEngine>,
            qwen3_embed_tokenizer(),
        )));

    let auth = [("Authorization", "Bearer embed-secret-key")];

    // Auth middleware protects /v1/embeddings.
    let unauth = http_tcp(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"cpu-embed","input":"hi"}"#),
    )
    .await;
    assert_eq!(unauth.status, 401);

    // GET /v1/models lists both GPU chat and 0-VRAM CPU embedding models.
    let models = http_tcp_with_headers(srv.addr, "GET", "/v1/models", None, &auth)
        .await
        .ok_json();
    let arr = models["data"].as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["id"], "chat-gpu");
    assert_eq!(arr[1]["id"], "cpu-embed");
    assert_eq!(arr[1]["device"], "cpu");
    assert_eq!(arr[1]["vram_bytes"], 0);
    assert_eq!(arr[1]["dimensions"], 16);

    // Chat request routes to chat engine.
    let chat_r = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"chat-gpu","messages":[{"role":"user","content":"hi"}],"stream":false}"#),
        &auth,
    )
    .await;
    assert_eq!(chat_r.status, 200);
    assert_eq!(chat_engine.recorded.lock().unwrap().len(), 1);
    assert_eq!(embed_engine.call_count(), 0);

    // Chat request targeting embedding model is rejected cleanly without touching chat engine.
    let wrong_chat = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"cpu-embed","messages":[{"role":"user","content":"hi"}],"stream":false}"#),
        &auth,
    )
    .await;
    assert_eq!(wrong_chat.status, 400);
    assert_eq!(wrong_chat.json()["error"]["code"], "model_not_chat");
    assert_eq!(chat_engine.recorded.lock().unwrap().len(), 1);

    // Embedding request targeting chat model returns 400 without touching either engine.
    let wrong_emb = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"chat-gpu","input":"hi"}"#),
        &auth,
    )
    .await;
    assert_eq!(wrong_emb.status, 400);
    assert_eq!(wrong_emb.json()["error"]["code"], "model_not_embedding");

    // Embedding request targeting unknown model returns 404.
    let missing = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"unknown-model","input":"hi"}"#),
        &auth,
    )
    .await;
    assert_eq!(missing.status, 404);
    assert_eq!(missing.json()["error"]["code"], "model_not_found");

    // Valid embedding request routes strictly to CPU embedding engine.
    let ok_emb = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"cpu-embed","input":"hi"}"#),
        &auth,
    )
    .await;
    assert_eq!(ok_emb.status, 200);
    assert_eq!(embed_engine.call_count(), 1);
    assert_eq!(chat_engine.recorded.lock().unwrap().len(), 1);

    srv.shutdown().await;
}

#[tokio::test]
async fn standalone_embedding_only_daemon_serves_ready_models_and_embeddings_without_gpu() {
    let backend = ScriptedBackend::queued(qwen_tokenizer(), vec![]);
    let (state, actor_task) = start_daemon(DaemonConfig::default(), ModelRegistry::new(), backend);
    let embed_engine = Arc::new(RecordingEmbedEngine::new("standalone-embed", 8, 32));
    state.register_embedding_model(Arc::new(EmbeddingSession::new(
        "standalone-embed",
        Arc::clone(&embed_engine) as Arc<dyn EmbeddingEngine>,
        qwen3_embed_tokenizer(),
    )));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_daemon_router_with_auth(Arc::clone(&state), CorsPolicy::AllowAll, None);
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Standalone embedding daemon reports ready & lists CPU embedding model.
    let ready = http_tcp(addr, "GET", "/ready", None).await.ok_json();
    assert_eq!(ready["status"], "ready");
    assert_eq!(ready["embedding_models"], json!(["standalone-embed"]));

    let models = http_tcp(addr, "GET", "/v1/models", None).await.ok_json();
    assert_eq!(models["data"].as_array().unwrap().len(), 1);
    assert_eq!(models["data"][0]["id"], "standalone-embed");
    assert_eq!(models["data"][0]["vram_bytes"], 0);

    let emb = http_tcp(
        addr,
        "POST",
        "/v1/embeddings",
        Some(r#"{"model":"standalone-embed","input":"zero vram"}"#),
    )
    .await;
    assert_eq!(emb.status, 200);
    assert_eq!(embed_engine.call_count(), 1);

    let chat_other = http_tcp(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"some-chat","messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(chat_other.status, 503);

    state.trigger_shutdown();
    server_task.abort();
    let _ = actor_task.await;
}
