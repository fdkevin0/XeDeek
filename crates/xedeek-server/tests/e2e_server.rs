//! End-to-end HTTP + SSE integration tests for `xedeek-server` using a
//! deterministic mock [`InferenceEngine`] over a real loopback TCP listener.

mod common;
#[path = "common/loaded.rs"]
mod loaded;

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_runtime::telemetry::{HardwareCostMetrics, ModelRuntimeInfo};
use xedeek_server::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, LoadRequest, SessionConfig,
    TokenBatch,
};

use common::{http_tcp, make_test_tokenizer as build_tok};
use loaded::{LoadedTestServer, ParsedSse};

fn make_test_tokenizer() -> Arc<BpeTokenizer> {
    build_tok("qwen")
}

struct MockEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
    append_eos: bool,
}

#[async_trait]
impl InferenceEngine for MockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-qwen3.8".into(),
            max_ctx: 4096,
            hot_cap: 16,
            num_experts: 128,
            moe_quant: "w3a16_g64".into(),
            vram_used_bytes: 1_000_000,
            vram_cap_bytes: 16_000_000,
            dflash2_enabled: true,
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let mut ids = self.tok.encode(&self.reply_text).unwrap();
        if self.append_eos && req.eos_id >= 0 {
            ids.push(req.eos_id);
        }
        ids.truncate(ids.len().min(req.max_tokens));

        let mut emitted = Vec::new();
        for chunk in ids.chunks(2) {
            if cancel.is_cancelled() {
                return Ok(GenMetrics {
                    generated: emitted,
                    cancelled: true,
                    ..Default::default()
                });
            }
            emitted.extend_from_slice(chunk);
            let _ = tx.send(TokenBatch::from_tokens(chunk.to_vec())).await;
            tokio::task::yield_now().await;
        }
        Ok(GenMetrics {
            generated: emitted,
            cached_tokens: 4,
            prefill_ms: 10.0,
            decode_ms: 25.0,
            tok_s: 120.0,
            verify_rounds: 3,
            spec_proposed_tokens: 9,
            spec_accepted_tokens: 7,
            accept_rate: 7.0 / 9.0,
            avg_k: 3.0,
            tokens_per_step: 3.33,
            ms_per_step: 8.33,
            cache_tier: 2,
            route_wait_ms: 2.0,
            cpu_cold_ms: 8.0,
            host_ram_gb_s: 32.0,
            draft_ms: 4.0,
            lm_head_ms: 1.5,
            commit_ms: 0.5,
            hw: HardwareCostMetrics {
                nvme_read_bytes: 2048,
                ddr5_read_bytes: 1_000_000,
                pcie_h2d_bytes: 4096,
                pcie_d2h_bytes: 512,
                vram_read_bytes: 8_000_000,
                gpu_joules: 1.25,
                cpu_utime_ms: 10.0,
                cpu_stime_ms: 2.0,
                cpu_nivcsw: 1,
                cpu_dominated_layers_pct: 25.0,
                itl_p95_ms: 12.0,
                max_stall_ms: 15.0,
                batch_cold_dedup_ratio: 1.25,
                eplb_hits_before_eviction: 9.5,
                spin_wait_fallback_rate: 0.1,
                ..Default::default()
            },
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn end_to_end_http_and_sse_with_mock_engine() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(MockEngine {
        tok: Arc::clone(&tok),
        reply_text: "<think>\nplan\n</think>\n\nHello 世界!".into(),
        append_eos: true,
    });
    let srv = LoadedTestServer::start(
        "mock-qwen3.8",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let r = http_tcp(srv.addr, "GET", "/health", None).await;
    assert_eq!((r.status, r.json()["status"].as_str()), (200, Some("ok")));
    let r = http_tcp(srv.addr, "GET", "/", None).await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("XeDeek Observability"));
    let r = http_tcp(srv.addr, "GET", "/v1/models", None).await;
    assert_eq!(
        (r.status, r.json()["data"][0]["id"].as_str()),
        (200, Some("mock-qwen3.8"))
    );

    let ns_req = json!({"model": "mock-qwen3.8", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "stream": false}).to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&ns_req)).await;
    assert_eq!(r.status, 200);
    let ns = r.json();
    assert_eq!(ns["object"], "chat.completion");
    assert_eq!(ns["choices"][0]["finish_reason"], "stop");
    assert_eq!(ns["choices"][0]["message"]["reasoning_content"], "plan\n");
    assert_eq!(ns["choices"][0]["message"]["content"], "Hello 世界!");
    assert_eq!(ns["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
    assert_eq!(ns["timings"]["hw"]["ddr5_read_bytes"], 1_000_000);
    assert_eq!(ns["timings"]["hw"]["vram_read_bytes"], 8_000_000);
    assert_eq!(ns["timings"]["hw"]["cpu_dominated_layers_pct"], 25.0);

    let r = http_tcp(srv.addr, "GET", "/dashboard", None).await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("XeDeek Observability"));

    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some("{not-json")).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_json"))
    );

    let stop_req = json!({"model": "mock-qwen3.8", "messages": [{"role": "user", "content": "hi"}], "stop": ["世界"], "stream": false}).to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&stop_req)).await;
    assert_eq!(r.status, 200);
    let sj = r.json();
    assert_eq!(sj["choices"][0]["finish_reason"], "stop");
    assert_eq!(sj["choices"][0]["message"]["content"], "Hello ");

    let sse_req = json!({"model": "mock-qwen3.8", "messages": [{"role": "user", "content": "hi"}], "stream": true, "stream_options": {"include_usage": true}}).to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(r.status, 200);
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .to_ascii_lowercase()
        .contains("text/event-stream"));
    let sse = ParsedSse::parse(&r.body);
    assert!(sse.saw_done);
    assert!(sse.chunks.iter().any(|c| c.get("usage").is_some()));
    let (reasoning, content, _, _) = sse.collect_chat_deltas();
    assert_eq!(
        (reasoning.as_str(), content.as_str()),
        ("plan\n", "Hello 世界!")
    );

    let r = http_tcp(srv.addr, "GET", "/metrics", None).await;
    assert_eq!(r.status, 200);
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .to_ascii_lowercase()
        .contains("application/openmetrics-text; version=1.0.0; charset=utf-8"));
    assert!(r
        .body
        .contains("xedeek_requests_total{model=\"mock-qwen3.8\",finish_reason=\"stop\"} 3"));
    assert!(r
        .body
        .contains("xedeek_http_rejections_total{code=\"400\"} 1"));
    assert!(r
        .body
        .contains("xedeek_time_to_first_token_seconds_count{model=\"mock-qwen3.8\"} 3"));
    assert!(r
        .body
        .contains("xedeek_inter_token_latency_seconds_count{model=\"mock-qwen3.8\"}"));
    assert!(r
        .body
        .contains("xedeek_request_prompt_tokens_count{model=\"mock-qwen3.8\"} 3"));
    assert!(r
        .body
        .contains("xedeek_request_generation_tokens_count{model=\"mock-qwen3.8\"} 3"));
    assert!(r
        .body
        .contains("xedeek_spec_accept_length_total{model=\"mock-qwen3.8\",len=\"0\"}"));
    assert!(r
        .body
        .contains("xedeek_kv_cache_usage_ratio{model=\"mock-qwen3.8\"} 0"));
    assert!(r.body.contains("xedeek_vram_read_bytes_total 16000000"));
    assert!(r.body.contains("xedeek_cpu_dominated_layers_pct 25"));

    let r = http_tcp(srv.addr, "GET", "/api/metrics", None).await;
    assert_eq!(r.status, 200);
    let api = r.json();
    assert_eq!(api["prewarm_complete"], true);
    assert_eq!(api["requests"]["total"], 3);
    assert_eq!(api["recent_requests"].as_array().unwrap().len(), 3);
    assert_eq!(api["physics"]["cpu_dominated_layers_pct"], 25.0);
    assert_eq!(api["physics"]["max_stall_ms"], 15.0);
    assert_eq!(api["recent_requests"][0]["hw"]["pcie_h2d_bytes"], 4096);

    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calls_sse_and_non_streaming() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(MockEngine {
        tok: Arc::clone(&tok),
        reply_text: "Checking.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>".into(),
        append_eos: true,
    });
    let srv = LoadedTestServer::start(
        "mock-tools",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let req = json!({"model": "mock-tools", "messages": [{"role": "user", "content": "Weather?"}], "tools": [{"type": "function", "function": {"name": "get_weather"}}], "stream": false}).to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&req)).await;
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(j["choices"][0]["message"]["content"], "Checking.");
    assert_eq!(
        j["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    let sse_req = json!({"model": "mock-tools", "messages": [{"role": "user", "content": "Weather?"}], "tools": [{"type": "function", "function": {"name": "get_weather"}}], "stream": true}).to_string();
    let rs = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(rs.status, 200);
    let (_, _, tcs, fr) = ParsedSse::parse(&rs.body).collect_chat_deltas();
    assert_ne!(tcs, [] as [Value; 0]);
    assert_eq!(fr.as_deref(), Some("tool_calls"));
    srv.shutdown().await;
}

struct BarrierMockEngine {
    entered: mpsc::Sender<()>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl InferenceEngine for BarrierMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-cb".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let _ = self.entered.send(()).await;
        self.release.notified().await;
        let _ = tx.send(TokenBatch::from_tokens(vec![65])).await;
        Ok(GenMetrics {
            generated: vec![65],
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ready_endpoint_and_503_fail_fast_overflow() {
    let tok = make_test_tokenizer();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(tokio::sync::Notify::new());
    let engine = Arc::new(BarrierMockEngine {
        entered: entered_tx,
        release: Arc::clone(&release),
    });
    let srv = LoadedTestServer::start(
        "mock-cb",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            max_batch_size: 2,
            fail_fast_on_full: true,
            ..Default::default()
        },
    )
    .await;

    let r = http_tcp(srv.addr, "GET", "/ready", None).await;
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(
        (
            j["status"].as_str(),
            j["max_batch_size"].as_u64(),
            j["available_slots"].as_u64()
        ),
        (Some("ready"), Some(2), Some(2))
    );

    srv.state.lifecycle().unload(false).await.unwrap();
    assert_eq!(http_tcp(srv.addr, "GET", "/ready", None).await.status, 503);
    assert_eq!(http_tcp(srv.addr, "GET", "/health", None).await.status, 200);
    let body = json!({"model": "mock-cb", "messages": [{"role": "user", "content": "hi"}], "stream": false}).to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&body)).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (503, Some("no_model_loaded"))
    );

    let (tx, _rx) = mpsc::channel(8);
    srv.state
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "mock-cb".into(),
                ..LoadRequest::default()
            },
            tx,
        )
        .await
        .unwrap();
    let (addr, b1, b2) = (srv.addr, body.clone(), body.clone());
    let req1 =
        tokio::spawn(
            async move { http_tcp(addr, "POST", "/v1/chat/completions", Some(&b1)).await },
        );
    let req2 =
        tokio::spawn(
            async move { http_tcp(addr, "POST", "/v1/chat/completions", Some(&b2)).await },
        );
    entered_rx.recv().await.unwrap();
    entered_rx.recv().await.unwrap();

    let r = http_tcp(srv.addr, "GET", "/ready", None).await;
    assert_eq!(
        (r.status, r.json()["available_slots"].as_u64()),
        (200, Some(0))
    );

    let ovf = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&body)).await;
    assert_eq!(
        (
            ovf.status,
            ovf.header("retry-after"),
            ovf.json()["error"]["code"].as_str()
        ),
        (503, Some("1"), Some("server_busy"))
    );

    let mm_body = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/disallowed.png"}}]}]}).to_string();
    let mm = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&mm_body)).await;
    assert_eq!(
        (mm.status, mm.json()["error"]["code"].as_str()),
        (503, Some("server_busy"))
    );

    let prom = http_tcp(srv.addr, "GET", "/metrics", None).await;
    assert_eq!(prom.status, 200);
    assert!(prom
        .body
        .contains(r#"xedeek_http_rejections_total{code="503"} 2"#));
    assert!(prom
        .body
        .contains(r#"xedeek_http_rejections_total{code="429"} 0"#));

    release.notify_waiters();
    assert_eq!(req1.await.unwrap().status, 200);
    assert_eq!(req2.await.unwrap().status, 200);
    srv.shutdown().await;
}

struct FailingEngine;

#[async_trait]
impl InferenceEngine for FailingEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "failing-mock".into(),
            max_ctx: 2048,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        _tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        Err(InferenceError::Execution(
            "/private/host/weights/secret-model: device lost".into(),
        ))
    }
}

#[tokio::test]
async fn strict_openai_validation_sanitized_500_and_cors_policy() {
    let srv = LoadedTestServer::start(
        "failing-mock",
        Arc::new(FailingEngine),
        make_test_tokenizer(),
        SessionConfig::default(),
    )
    .await;

    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-0.5}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-5}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"top_p":2.0}"#)
        )
        .await
        .status,
        400
    );

    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(r.status, 500);
    assert!(!r.body.contains("/private/host/weights/secret-model"));
    assert_eq!(r.json()["error"]["message"], "Internal inference error");

    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("127.0.0.1", None),
        xedeek_server::CorsPolicy::AllowAll
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("::1", None),
        xedeek_server::CorsPolicy::AllowAll
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("0.0.0.0", None),
        xedeek_server::CorsPolicy::SameOrigin
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("0.0.0.0", Some("*")),
        xedeek_server::CorsPolicy::AllowAll
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins(
            "0.0.0.0",
            Some("https://app.example.com")
        ),
        xedeek_server::CorsPolicy::RestrictOrigins(vec![axum::http::HeaderValue::from_static(
            "https://app.example.com"
        )])
    );
    srv.shutdown().await;
}

struct RecordingEosEngine {
    seen_eos_ids: Mutex<Vec<i32>>,
    seen_sys_prefixes: Mutex<Vec<usize>>,
}

#[async_trait]
impl InferenceEngine for RecordingEosEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-eos".into(),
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
        self.seen_eos_ids.lock().unwrap().push(req.eos_id);
        self.seen_sys_prefixes
            .lock()
            .unwrap()
            .push(req.cache_plan.sys_prefix_len);
        let tokens = vec![65, 66, 302];
        let _ = tx.send(TokenBatch::from_tokens(tokens.clone())).await;
        Ok(GenMetrics {
            generated: tokens,
            prefill_ms: 5.0,
            decode_ms: 10.0,
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ignore_eos_sets_negative_one_and_preserves_prefix_checkpoints() {
    let engine = Arc::new(RecordingEosEngine {
        seen_eos_ids: Mutex::new(Vec::new()),
        seen_sys_prefixes: Mutex::new(Vec::new()),
    });
    let srv = LoadedTestServer::start(
        "mock-eos",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        make_test_tokenizer(),
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let msgs = json!([{"role": "system", "content": "You are a concise assistant."}, {"role": "user", "content": "hi"}]);
    let r1 = http_tcp(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(
            &json!({"model": "mock-eos", "messages": msgs, "max_tokens": 8, "stream": false})
                .to_string(),
        ),
    )
    .await;
    assert_eq!(
        (r1.status, r1.json()["choices"][0]["finish_reason"].as_str()),
        (200, Some("stop"))
    );

    let r2 = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&json!({"model": "mock-eos", "messages": msgs, "max_tokens": 8, "ignore_eos": true, "stream": false}).to_string())).await;
    assert_eq!(
        (r2.status, r2.json()["choices"][0]["finish_reason"].as_str()),
        (200, Some("length"))
    );

    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}],"ignore_eos":"yes"}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(*engine.seen_eos_ids.lock().unwrap(), vec![302, -1]);
    let sys_prefixes = engine.seen_sys_prefixes.lock().unwrap().clone();
    assert!(sys_prefixes[0] > 0 && sys_prefixes[0] == sys_prefixes[1]);
    srv.shutdown().await;
}

struct GatedPrefillEngine {
    entered: mpsc::Sender<usize>,
    release: Arc<tokio::sync::Notify>,
    call_idx: std::sync::atomic::AtomicUsize,
    reported_prefill_ms: f64,
}

#[async_trait]
impl InferenceEngine for GatedPrefillEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-ttft".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let idx = self
            .call_idx
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let _ = self.entered.send(idx).await;
        self.release.notified().await;
        let _ = tx.send(TokenBatch::from_tokens(vec![65, 66])).await;
        Ok(GenMetrics {
            generated: vec![65, 66],
            prefill_ms: self.reported_prefill_ms,
            decode_ms: 2.0,
            ..Default::default()
        })
    }
}

async fn verify_ttft_and_queue_wait(
    endpoint: &'static str,
    fast_body: String,
    blocker_body: String,
    queued_sse_body: String,
) {
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(tokio::sync::Notify::new());
    let engine = Arc::new(GatedPrefillEngine {
        entered: entered_tx,
        release: Arc::clone(&release),
        call_idx: std::sync::atomic::AtomicUsize::new(0),
        reported_prefill_ms: 42.5,
    });
    let srv = LoadedTestServer::start(
        "mock-ttft",
        engine,
        make_test_tokenizer(),
        SessionConfig {
            max_ctx: 4096,
            max_batch_size: 1,
            max_queued_requests: 4,
            fail_fast_on_full: false,
            ..Default::default()
        },
    )
    .await;

    let addr = srv.addr;
    let ns_task =
        tokio::spawn(async move { http_tcp(addr, "POST", endpoint, Some(&fast_body)).await });
    assert_eq!(entered_rx.recv().await, Some(0));
    release.notify_one();
    let ns_r = ns_task.await.unwrap();
    assert_eq!(ns_r.status, 200);
    let ns_json = ns_r.json();
    let ns_prefill_ms = ns_json["timings"]["prefill_ms"].as_f64().unwrap();
    let ns_ttft_ms = ns_json["timings"]["ttft_ms"].as_f64().unwrap();
    assert!((ns_prefill_ms - 42.5).abs() < 1e-6);
    assert!(ns_ttft_ms > 0.0 && (ns_ttft_ms - 42.5).abs() > 1.0);

    let blocker_task =
        tokio::spawn(async move { http_tcp(addr, "POST", endpoint, Some(&blocker_body)).await });
    assert_eq!(entered_rx.recv().await, Some(1));
    let queued_task =
        tokio::spawn(async move { http_tcp(addr, "POST", endpoint, Some(&queued_sse_body)).await });
    while srv.state.queued_requests() == 0 {
        tokio::task::yield_now().await;
    }
    release.notify_one();
    assert_eq!(entered_rx.recv().await, Some(2));
    release.notify_one();

    assert_eq!(blocker_task.await.unwrap().status, 200);
    let qr = queued_task.await.unwrap();
    assert_eq!(qr.status, 200);
    let usage_chunk = ParsedSse::parse(&qr.body)
        .chunks
        .into_iter()
        .find(|v| v.get("timings").is_some())
        .expect("SSE timings chunk");
    let q_wait_ms = usage_chunk["timings"]["queue_wait_ms"].as_f64().unwrap();
    let q_ttft_ms = usage_chunk["timings"]["ttft_ms"].as_f64().unwrap();
    let q_prefill_ms = usage_chunk["timings"]["prefill_ms"].as_f64().unwrap();
    assert!(q_wait_ms > 0.0 && q_ttft_ms >= q_wait_ms && (q_prefill_ms - 42.5).abs() < 1e-6);

    let prom = http_tcp(srv.addr, "GET", "/metrics", None).await;
    assert_eq!(prom.status, 200);
    assert!(prom
        .body
        .contains("xedeek_time_to_first_token_seconds_count{model=\"mock-ttft\"} 3"));
    assert!(prom
        .body
        .contains("xedeek_request_prefill_time_seconds_count{model=\"mock-ttft\"} 3"));
    assert!(prom
        .body
        .contains("xedeek_request_prefill_time_seconds_sum{model=\"mock-ttft\"} 0.1275"));
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ttft_ms_tracks_arrival_to_first_token_distinct_from_compute_prefill() {
    verify_ttft_and_queue_wait(
        "/v1/chat/completions",
        json!({"model": "mock-ttft", "messages": [{"role": "user", "content": "fast"}], "stream": false}).to_string(),
        json!({"model": "mock-ttft", "messages": [{"role": "user", "content": "blocker"}], "stream": false}).to_string(),
        json!({"model": "mock-ttft", "messages": [{"role": "user", "content": "queued"}], "stream": true, "stream_options": {"include_usage": true}}).to_string(),
    )
    .await;
}

struct RecordingCompletionEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
    seen_prompt_ids: Mutex<Vec<Vec<i32>>>,
    seen_eos_ids: Mutex<Vec<i32>>,
}

#[async_trait]
impl InferenceEngine for RecordingCompletionEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-raw".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.seen_prompt_ids
            .lock()
            .unwrap()
            .push(req.prompt_ids.clone());
        self.seen_eos_ids.lock().unwrap().push(req.eos_id);
        let mut ids = self.tok.encode(&self.reply_text).unwrap();
        ids.push(302);
        ids.truncate(ids.len().min(req.max_tokens));
        let mut emitted = Vec::new();
        for chunk in ids.chunks(2) {
            if cancel.is_cancelled() {
                return Ok(GenMetrics {
                    generated: emitted,
                    cancelled: true,
                    ..Default::default()
                });
            }
            emitted.extend_from_slice(chunk);
            let _ = tx.send(TokenBatch::from_tokens(chunk.to_vec())).await;
            tokio::task::yield_now().await;
        }
        Ok(GenMetrics {
            generated: emitted,
            cached_tokens: 4,
            prefill_ms: 8.5,
            decode_ms: 16.0,
            tok_s: 140.0,
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_non_streaming_and_streaming_raw_prompt_without_chat_template() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(RecordingCompletionEngine {
        tok: Arc::clone(&tok),
        reply_text: "<think>raw</think> Hello 世界!".into(),
        seen_prompt_ids: Mutex::new(Vec::new()),
        seen_eos_ids: Mutex::new(Vec::new()),
    });
    let srv = LoadedTestServer::start(
        "mock-raw",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&tok),
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let raw_prompt = "Question: 2 + 2 =\nAnswer:";
    let expected_prompt_ids = tok.encode(raw_prompt).unwrap();

    let r = http_tcp(srv.addr, "POST", "/v1/completions", Some(&json!({"model": "mock-raw", "prompt": raw_prompt, "temperature": 0.0, "max_tokens": 64, "stream": false}).to_string())).await;
    assert_eq!(r.status, 200);
    let ns = r.json();
    assert!(ns["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(ns["object"], "text_completion");
    assert_eq!(ns["model"], "mock-raw");
    assert_eq!(ns["choices"][0]["index"], 0);
    assert!(ns["choices"][0]["logprobs"].is_null());
    assert_eq!(ns["choices"][0]["text"], "<think>raw</think> Hello 世界!");
    assert_eq!(ns["choices"][0]["finish_reason"], "stop");
    assert_eq!(ns["usage"]["prompt_tokens"], expected_prompt_ids.len());
    assert_eq!(ns["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
    assert!(ns["timings"]["ttft_ms"].as_f64().unwrap() > 0.0);

    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/completions",
        Some(
            &json!({"model": "mock-raw", "prompt": ["Hello"], "stop": "世界", "stream": false})
                .to_string(),
        ),
    )
    .await;
    assert_eq!(r.status, 200);
    let sj = r.json();
    assert_eq!(sj["object"], "text_completion");
    assert_eq!(sj["choices"][0]["text"], "<think>raw</think> Hello ");
    assert_eq!(sj["choices"][0]["finish_reason"], "stop");

    let rs = http_tcp(srv.addr, "POST", "/v1/completions", Some(&json!({"model": "mock-raw", "prompt": raw_prompt, "stream": true, "stream_options": {"include_usage": true}}).to_string())).await;
    assert_eq!(rs.status, 200);
    assert!(rs
        .header("content-type")
        .unwrap_or("")
        .to_ascii_lowercase()
        .contains("text/event-stream"));
    let sse = ParsedSse::parse(&rs.body);
    assert!(sse.saw_done && sse.chunks.len() >= 3);
    assert!(sse.chunks.iter().all(
        |c| c["object"] == "text_completion" && c["id"].as_str().unwrap().starts_with("cmpl-")
    ));
    let streamed_text: String = sse
        .chunks
        .iter()
        .filter_map(|c| c["choices"].get(0).and_then(|ch| ch["text"].as_str()))
        .collect();
    assert_eq!(streamed_text, "<think>raw</think> Hello 世界!");
    assert!(sse
        .chunks
        .iter()
        .filter_map(|c| c["choices"].get(0))
        .all(|ch| ch["index"] == 0 && ch["logprobs"].is_null()));
    assert_eq!(
        sse.chunks[sse.chunks.len() - 2]["choices"][0]["finish_reason"],
        "stop"
    );
    let usage = &sse.chunks[sse.chunks.len() - 1];
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], expected_prompt_ids.len());
    assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
    assert!(usage["timings"]["ttft_ms"].as_f64().unwrap() > 0.0);

    let seen_prompts = engine.seen_prompt_ids.lock().unwrap().clone();
    assert_eq!(seen_prompts[0], expected_prompt_ids);
    assert_eq!(seen_prompts[1], tok.encode("Hello").unwrap());
    assert_eq!(seen_prompts[2], expected_prompt_ids);
    assert!(!seen_prompts[0].contains(&301));

    let prom = http_tcp(srv.addr, "GET", "/metrics", None).await;
    assert_eq!(prom.status, 200);
    assert!(prom
        .body
        .contains("xedeek_requests_total{model=\"mock-raw\",finish_reason=\"stop\"} 3"));
    assert!(prom
        .body
        .contains("xedeek_time_to_first_token_seconds_count{model=\"mock-raw\"} 3"));
    assert!(prom
        .body
        .contains("xedeek_request_prompt_tokens_count{model=\"mock-raw\"} 3"));
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_ignore_eos_validation_errors_and_sanitized_500() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(RecordingCompletionEngine {
        tok: Arc::clone(&tok),
        reply_text: "AB".into(),
        seen_prompt_ids: Mutex::new(Vec::new()),
        seen_eos_ids: Mutex::new(Vec::new()),
    });
    let srv = LoadedTestServer::start(
        "mock-raw",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&tok),
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let r1 = http_tcp(
        srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","max_tokens":8}"#),
    )
    .await;
    assert_eq!(
        (r1.status, r1.json()["choices"][0]["finish_reason"].as_str()),
        (200, Some("stop"))
    );
    let r2 = http_tcp(
        srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","max_tokens":8,"ignore_eos":true}"#),
    )
    .await;
    assert_eq!(
        (r2.status, r2.json()["choices"][0]["finish_reason"].as_str()),
        (200, Some("length"))
    );
    assert_eq!(*engine.seen_eos_ids.lock().unwrap(), vec![302, -1]);

    assert_eq!(
        http_tcp(srv.addr, "POST", "/v1/completions", Some("{bad"))
            .await
            .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":""}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":["a","b"]}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":"hi","echo":true}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":"hi","temperature":-0.5}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":"hi","top_p":1.5}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":"hi","min_p":1.2}"#)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        http_tcp(
            srv.addr,
            "POST",
            "/v1/completions",
            Some(r#"{"prompt":"hi","max_tokens":0}"#)
        )
        .await
        .status,
        400
    );
    srv.shutdown().await;

    let fail_srv = LoadedTestServer::start(
        "failing-mock",
        Arc::new(FailingEngine),
        tok,
        SessionConfig::default(),
    )
    .await;
    let r500 = http_tcp(
        fail_srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi"}"#),
    )
    .await;
    assert_eq!(r500.status, 500);
    assert!(!r500.body.contains("/private/host/weights/secret-model"));
    assert_eq!(r500.json()["error"]["message"], "Internal inference error");

    let rsse = http_tcp(
        fail_srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","stream":true}"#),
    )
    .await;
    assert_eq!(rsse.status, 200);
    assert!(!rsse.body.contains("/private/host/weights/secret-model"));
    assert!(rsse.body.contains("Internal inference error"));
    fail_srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_ttft_ms_tracks_arrival_to_first_token_and_queue_wait() {
    verify_ttft_and_queue_wait(
        "/v1/completions",
        json!({"model": "mock-ttft", "prompt": "fast", "stream": false}).to_string(),
        json!({"model": "mock-ttft", "prompt": "blocker", "stream": false}).to_string(),
        json!({"model": "mock-ttft", "prompt": "queued", "stream": true, "stream_options": {"include_usage": true}}).to_string(),
    )
    .await;
}

struct LogprobAndFormatMockEngine {
    tok: Arc<BpeTokenizer>,
    seen_formats: Arc<Mutex<Vec<xedeek_server::ResponseFormatMode>>>,
    seen_logprobs: Arc<Mutex<Vec<Option<u8>>>>,
}

#[async_trait]
impl InferenceEngine for LogprobAndFormatMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-logprob".into(),
            max_ctx: 2048,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.seen_formats
            .lock()
            .unwrap()
            .push(req.sampling.response_format.clone());
        self.seen_logprobs
            .lock()
            .unwrap()
            .push(req.sampling.logprobs);
        let reply = match req.sampling.response_format {
            xedeek_server::ResponseFormatMode::JsonObject => r#"{"ok":true}"#,
            xedeek_server::ResponseFormatMode::JsonSchema(_) => r#"{"answer":42,"ok":true}"#,
            xedeek_server::ResponseFormatMode::Text => "Hi",
        };
        let mut ids = self.tok.encode(reply).unwrap();
        let top_k = req.sampling.logprobs.map(usize::from);
        for &tok_id in &ids {
            let mut logits = vec![-2.0f32; 256];
            logits[tok_id as usize] = 4.0;
            logits[b'?' as usize] = 1.0;
            logits[b'!' as usize] = 0.0;
            let logprobs = top_k.map_or_else(Vec::new, |k| {
                vec![xedeek_runtime::sampler::compute_token_logprob(
                    &logits,
                    tok_id as u32,
                    k,
                )]
            });
            let _ = tx
                .send(TokenBatch {
                    tokens: vec![tok_id],
                    logprobs,
                })
                .await;
            tokio::task::yield_now().await;
        }
        if req.eos_id >= 0 {
            ids.push(req.eos_id);
            let _ = tx.send(TokenBatch::from_tokens(vec![req.eos_id])).await;
        }
        Ok(GenMetrics {
            generated: ids,
            prefill_ms: 4.0,
            decode_ms: 6.0,
            tok_s: 200.0,
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn logprobs_and_response_format_end_to_end_http_and_sse() {
    let tok = make_test_tokenizer();
    let seen_formats = Arc::new(Mutex::new(Vec::new()));
    let seen_logprobs = Arc::new(Mutex::new(Vec::new()));
    let engine = Arc::new(LogprobAndFormatMockEngine {
        tok: Arc::clone(&tok),
        seen_formats: Arc::clone(&seen_formats),
        seen_logprobs: Arc::clone(&seen_logprobs),
    });
    let srv = LoadedTestServer::start("mock-logprob", engine, tok, SessionConfig::default()).await;

    // 1. Validation errors (HTTP 400).
    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"top_logprobs":2}"#),
    )
    .await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_logprobs"))
    );
    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21}"#),
    )
    .await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_logprobs"))
    );
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema"}}"#)).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_response_format"))
    );
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"   ","schema":{"type":"object"}}}}"#)).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_response_format"))
    );
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad_schema","schema":[1,2,3]}}}"#)).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_response_format"))
    );
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(r##"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad_ref","schema":{"$ref":"#/$defs/DoesNotExist"}}}}"##)).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_response_format"))
    );
    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","logprobs":25}"#),
    )
    .await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (400, Some("invalid_logprobs"))
    );

    // 2. Chat completions non-streaming with logprobs + top_logprobs=2.
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(r#"{"model":"mock-logprob","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"stream":false}"#)).await;
    assert_eq!(r.status, 200);
    let v = r.json();
    assert_eq!(v["choices"][0]["message"]["content"], "Hi");
    let lps = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(
        (
            lps.len(),
            lps[0]["token"].as_str(),
            lps[1]["token"].as_str()
        ),
        (2, Some("H"), Some("i"))
    );
    assert_eq!(
        (&lps[0]["bytes"], &lps[1]["bytes"]),
        (&json!([72]), &json!([105]))
    );
    assert!(lps[0]["logprob"].as_f64().unwrap() <= 0.0);
    assert_eq!(lps[0]["top_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(
        (
            lps[0]["top_logprobs"][0]["token"].as_str(),
            lps[0]["top_logprobs"][1]["token"].as_str()
        ),
        (Some("H"), Some("?"))
    );

    // 3. Chat SSE with logprobs + json_object forwarding.
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(r#"{"model":"mock-logprob","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"response_format":{"type":"json_object"},"stream":true}"#)).await;
    assert_eq!(r.status, 200);
    let chat_sse_lps: Vec<Value> = ParsedSse::parse(&r.body)
        .chunks
        .into_iter()
        .filter_map(|v| v["choices"][0]["logprobs"]["content"].as_array().cloned())
        .flatten()
        .collect();
    assert_eq!(chat_sse_lps.len(), r#"{"ok":true}"#.len());
    assert_eq!(chat_sse_lps[0]["token"], "{");
    assert_eq!(chat_sse_lps[0]["top_logprobs"].as_array().unwrap().len(), 2);

    // 3b. Chat non-streaming with valid json_schema forwarding.
    let expected_schema = json!({"type": "object", "properties": {"answer": {"type": "integer"}, "ok": {"type": "boolean"}}, "required": ["answer", "ok"], "additionalProperties": false});
    let schema_req = json!({"model": "mock-logprob", "messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "answer_payload", "description": "Structured answer", "strict": true, "schema": expected_schema}}, "stream": false}).to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&schema_req)).await;
    assert_eq!(
        (
            r.status,
            r.json()["choices"][0]["message"]["content"].as_str()
        ),
        (200, Some(r#"{"answer":42,"ok":true}"#))
    );

    // 4. Legacy /v1/completions non-streaming & SSE with logprobs=2.
    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"mock-logprob","prompt":"hello","logprobs":2,"stream":false}"#),
    )
    .await;
    assert_eq!(r.status, 200);
    let v = r.json();
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(
        (
            v["choices"][0]["text"].as_str(),
            &lp["tokens"],
            &lp["text_offset"]
        ),
        (Some("Hi"), &json!(["H", "i"]), &json!([0, 1]))
    );
    assert_eq!(
        (
            lp["token_logprobs"].as_array().unwrap().len(),
            lp["top_logprobs"].as_array().unwrap().len()
        ),
        (2, 2)
    );
    assert!(lp["top_logprobs"][0].get("H").is_some() && lp["top_logprobs"][0].get("?").is_some());

    let r = http_tcp(
        srv.addr,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"mock-logprob","prompt":"hello","logprobs":2,"stream":true}"#),
    )
    .await;
    assert_eq!(r.status, 200);
    let text_lp: Vec<Value> = ParsedSse::parse(&r.body)
        .chunks
        .into_iter()
        .filter(|v| v["choices"][0]["logprobs"].is_object())
        .map(|v| v["choices"][0]["logprobs"].clone())
        .collect();
    assert_eq!(text_lp.len(), 2);
    assert_eq!(
        (&text_lp[0]["tokens"], &text_lp[0]["text_offset"]),
        (&json!(["H"]), &json!([0]))
    );
    assert_eq!(
        (&text_lp[1]["tokens"], &text_lp[1]["text_offset"]),
        (&json!(["i"]), &json!([1]))
    );

    assert_eq!(
        *seen_formats.lock().unwrap(),
        vec![
            xedeek_server::ResponseFormatMode::Text,
            xedeek_server::ResponseFormatMode::JsonObject,
            xedeek_server::ResponseFormatMode::JsonSchema(expected_schema),
            xedeek_server::ResponseFormatMode::Text,
            xedeek_server::ResponseFormatMode::Text,
        ]
    );
    assert_eq!(
        *seen_logprobs.lock().unwrap(),
        vec![Some(2), Some(2), None, Some(2), Some(2)]
    );
    srv.shutdown().await;
}

fn generate_masked_json_object(seed: u64, vocab: &[Vec<u8>], eos_id: u32) -> String {
    let mut mask = xedeek_runtime::sampler::StructuredOutputMask::json_object(vocab, Some(eos_id))
        .expect("built-in object schema");
    let mut sampler =
        xedeek_runtime::sampler::TokenSampler::new(xedeek_runtime::sampler::SamplingParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed,
            ..Default::default()
        });
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut out = Vec::new();
    for step in 0..80 {
        let mut logits = vec![0.0f32; vocab.len()];
        for (i, slot) in logits.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add((i as u64) + 1);
            *slot = ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        }
        if step > 20 {
            for (i, piece) in vocab.iter().enumerate() {
                if matches!(piece.as_slice(), b"}" | b"]" | b"\"") {
                    logits[i] += 6.0;
                }
            }
        }
        mask.mask_logits(&mut logits);
        let tok = sampler.sample(&mut logits, &[]) as u32;
        assert!(
            mask.advance_token(tok),
            "masked sampler picked invalid token {tok}"
        );
        if tok == eos_id {
            break;
        }
        out.extend_from_slice(&vocab[tok as usize]);
    }
    String::from_utf8(out).expect("masked JSON must be valid UTF-8")
}

#[test]
fn json_object_mask_guarantees_serde_json_parseable_objects() {
    let vocab: Vec<Vec<u8>> = [
        &b"{"[..],
        b"}",
        b"[",
        b"]",
        b":",
        b",",
        b"\"",
        b" ",
        b"a",
        b"0",
        b"1",
        b"-",
        b".",
        b"e",
        b"true",
        b"false",
        b"null",
        b"\"key\":",
        b"\\n",
        b"\\u0041",
        b"\\uD83D\\uDE00",
        b"invalid\nraw",
        b"01",
        b"}junk",
        b"",
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect();
    let eos_id = (vocab.len() - 1) as u32;

    let v1: Value = serde_json::from_str(&generate_masked_json_object(1, &vocab, eos_id)).unwrap();
    let v2: Value = serde_json::from_str(&generate_masked_json_object(2, &vocab, eos_id)).unwrap();
    let v3: Value = serde_json::from_str(&generate_masked_json_object(3, &vocab, eos_id)).unwrap();
    let v4: Value = serde_json::from_str(&generate_masked_json_object(42, &vocab, eos_id)).unwrap();
    let v5: Value = serde_json::from_str(&generate_masked_json_object(99, &vocab, eos_id)).unwrap();
    assert!(v1.is_object() && v2.is_object() && v3.is_object() && v4.is_object() && v5.is_object());
}
