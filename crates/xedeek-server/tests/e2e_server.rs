//! End-to-end HTTP + SSE integration tests for `xedeek-server` using [`StubEngine`]
//! over a real loopback TCP listener.

mod common;

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;
use xedeek_frontend::vision::{inspect_image_header, VisionConfig, VisionEmbedding};
use xedeek_runtime::telemetry::{HardwareCostMetrics, ModelRuntimeInfo};
use xedeek_server::{
    CorsPolicy, GenMetrics, InferenceEngine, ResponseFormatMode, SessionConfig, VisionBackend,
    VisionBackendError,
};

use common::stub::{LoadedTestServer, StubEngine};
use common::{
    assert_json_subset, http_tcp, http_tcp_with_headers, load_req, qwen_tokenizer, ParsedSse,
};

fn assert_contains_all(haystack: &str, needles: &[&str]) {
    for &n in needles {
        assert!(haystack.contains(n), "missing `{n}` in:\n{haystack}");
    }
}

fn rich_mock_metrics() -> GenMetrics {
    GenMetrics {
        cached_tokens: 4,
        prefill_ms: 10.0,
        decode_ms: 25.0,
        tok_s: 120.0,
        hw: HardwareCostMetrics {
            ddr5_read_bytes: 1_000_000,
            vram_read_bytes: 8_000_000,
            cpu_dominated_layers_pct: 25.0,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn recording_engine(
    model: &str,
    reply: &str,
) -> (
    Arc<xedeek_frontend::tokenizer::ModelTokenizer>,
    Arc<StubEngine>,
) {
    let tok = qwen_tokenizer();
    let engine = StubEngine::text(Arc::clone(&tok), model, reply)
        .text_opts(Some(302), 2)
        .with(|e| {
            e.metrics = GenMetrics {
                cached_tokens: 4,
                prefill_ms: 8.5,
                decode_ms: 16.0,
                tok_s: 140.0,
                ..Default::default()
            };
        })
        .build();
    (tok, engine)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn end_to_end_http_and_sse_with_mock_engine() {
    let tok = qwen_tokenizer();
    let reply = "<think>\nplan\n</think>\n\nHello 世界!";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-qwen3.8", reply)
        .text_opts(None, 2)
        .with(|e| {
            e.info = ModelRuntimeInfo {
                model_name: "mock-qwen3.8".into(),
                max_ctx: 4096,
                hot_cap: 16,
                num_experts: 128,
                moe_quant: "w3a16_g64".into(),
                weight_precision: "native (W3A16/W4A16)".into(),
                kv_precision: "Q8_0".into(),
                vram_used_bytes: 1_000_000,
                vram_cap_bytes: 16_000_000,
                dflash2_enabled: true,
            };
            e.metrics = rich_mock_metrics();
        })
        .build();
    let srv = LoadedTestServer::start("mock-qwen3.8", engine, tok, SessionConfig::default()).await;

    assert_eq!(srv.get("/health").await.ok_json()["status"], "ok");
    let root = srv.get("/").await;
    assert!(root.status == 200 && root.body.contains("XeDeek Observability"));
    assert_eq!(
        srv.get("/v1/models").await.ok_json()["data"][0]["id"],
        "mock-qwen3.8"
    );

    let ns_body = r#"{"model":"mock-qwen3.8","messages":[{"role":"user","content":"hi"}],"temperature":0.0,"stream":false}"#;
    let ns = srv.post_chat(ns_body).await.ok_json();
    assert_json_subset(
        &ns,
        &json!({
            "object": "chat.completion",
            "choices": [{"finish_reason": "stop", "message": {"reasoning_content": "plan\n", "content": "Hello 世界!"}}],
            "usage": {"prompt_tokens_details": {"cached_tokens": 4}},
            "timings": {"hw": {"ddr5_read_bytes": 1_000_000, "vram_read_bytes": 8_000_000, "cpu_dominated_layers_pct": 25.0}}
        }),
    );

    let dash = srv.get("/dashboard").await;
    assert!(dash.status == 200 && dash.body.contains("XeDeek Observability"));
    let bad = srv.post_chat("{not-json").await;
    assert_eq!(bad.status, 400);
    assert_eq!(bad.json()["error"]["code"], "invalid_json");

    let stop_body = r#"{"model":"mock-qwen3.8","messages":[{"role":"user","content":"hi"}],"stop":["世界"],"stream":false}"#;
    assert_json_subset(
        &srv.post_chat(stop_body).await.ok_json(),
        &json!({"choices": [{"finish_reason": "stop", "message": {"content": "Hello "}}]}),
    );

    let sse_body = r#"{"model":"mock-qwen3.8","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#;
    let sse = srv.post_chat_sse(sse_body).await;
    assert!(sse.saw_done && sse.chunks.iter().any(|c| c.get("usage").is_some()));
    let (reasoning, content, _, _) = sse.collect_chat_deltas();
    assert_eq!(
        (reasoning.as_str(), content.as_str()),
        ("plan\n", "Hello 世界!")
    );

    let prom = srv.get("/metrics").await;
    assert_eq!(prom.status, 200);
    assert_contains_all(
        &prom.body,
        &[
            r#"xedeek_requests_total{model="mock-qwen3.8",finish_reason="stop"} 3"#,
            r#"xedeek_http_rejections_total{code="400"} 1"#,
            "xedeek_vram_read_bytes_total 16000000",
        ],
    );

    let api = srv.get("/api/metrics").await.ok_json();
    assert_eq!(api["recent_requests"].as_array().unwrap().len(), 3);
    assert_json_subset(
        &api,
        &json!({"prewarm_complete": true, "requests": {"total": 3}}),
    );
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calls_sse_and_non_streaming() {
    let reply = "Checking.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>";
    let srv =
        LoadedTestServer::start_text(common::qwen_tokenizer(), "mock-tools", 4096, reply).await;

    let ns_body = r#"{"model":"mock-tools","messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"get_weather"}}],"stream":false}"#;
    assert_json_subset(
        &srv.post_chat(ns_body).await.ok_json(),
        &json!({"choices": [{"finish_reason": "tool_calls", "message": {"content": "Checking.", "tool_calls": [{"function": {"name": "get_weather"}}]}}]}),
    );

    let sse_body = r#"{"model":"mock-tools","messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"get_weather"}}],"stream":true}"#;
    let (_, _, tcs, fr) = srv.post_chat_sse(sse_body).await.collect_chat_deltas();
    assert_ne!(tcs, [] as [Value; 0]);
    assert_eq!(fr.as_deref(), Some("tool_calls"));
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ready_endpoint_and_503_fail_fast_overflow() {
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(Notify::new());
    let engine = StubEngine::batches("mock-cb", vec![vec![65]])
        .barrier(entered_tx, Arc::clone(&release))
        .build();
    let cfg = SessionConfig {
        max_batch_size: 2,
        fail_fast_on_full: true,
        ..Default::default()
    };
    let srv = LoadedTestServer::start("mock-cb", engine, qwen_tokenizer(), cfg).await;

    assert_json_subset(
        &srv.get("/ready").await.ok_json(),
        &json!({"status": "ready", "max_batch_size": 2, "available_slots": 2}),
    );

    srv.state.lifecycle().unload(false).await.unwrap();
    assert_eq!(srv.get("/ready").await.status, 503);
    assert_eq!(srv.get("/health").await.status, 200);
    let body = r#"{"model":"mock-cb","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
    let r = srv.post_chat(body).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["error"]["code"], "no_model_loaded");

    let (tx, _rx) = mpsc::channel(8);
    srv.state
        .lifecycle()
        .load(load_req("mock-cb"), tx)
        .await
        .unwrap();
    let addr = srv.addr;
    let req1 =
        tokio::spawn(
            async move { http_tcp(addr, "POST", "/v1/chat/completions", Some(body)).await },
        );
    let req2 =
        tokio::spawn(
            async move { http_tcp(addr, "POST", "/v1/chat/completions", Some(body)).await },
        );
    entered_rx.recv().await.unwrap();
    entered_rx.recv().await.unwrap();

    assert_eq!(srv.get("/ready").await.ok_json()["available_slots"], 0);

    let ovf = srv.post_chat(body).await;
    assert_eq!(ovf.status, 503);
    assert_eq!(ovf.header("retry-after"), Some("1"));
    assert_eq!(ovf.json()["error"]["code"], "server_busy");

    let mm_body = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/disallowed.png"}}]}]}"#;
    let mm = srv.post_chat(mm_body).await;
    assert_eq!(mm.status, 503);
    assert_eq!(mm.json()["error"]["code"], "server_busy");

    let prom = srv.get("/metrics").await;
    assert_eq!(prom.status, 200);
    assert_contains_all(
        &prom.body,
        &[
            r#"xedeek_http_rejections_total{code="503"} 2"#,
            r#"xedeek_http_rejections_total{code="429"} 0"#,
        ],
    );

    release.notify_waiters();
    assert_eq!(req1.await.unwrap().status, 200);
    assert_eq!(req2.await.unwrap().status, 200);
    srv.shutdown().await;
}

#[tokio::test]
async fn plain_bpe_supports_completions_but_rejects_chat() {
    let tok = common::plain_tokenizer();
    let engine = StubEngine::text(Arc::clone(&tok), "plain", "世界").build();
    let srv = LoadedTestServer::start("plain", engine, tok, SessionConfig::default()).await;
    let chat = srv
        .post_chat(r#"{"messages":[{"role":"user","content":"hi"}]}"#)
        .await;
    assert_eq!(chat.status, 400);
    assert_eq!(chat.json()["error"]["code"], "unsupported_chat_template");
    let text = srv.post_cmpl(r#"{"prompt":"hi"}"#).await.ok_json();
    assert_eq!(text["choices"][0]["text"], "世界");
    srv.shutdown().await;
}

#[tokio::test]
async fn multimodal_image_request_requires_tokenizer_vision_tokens() {
    let img_req = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},{"type":"text","text":"Describe"}]}]}"#;

    let text_tok = common::qwen4_tokenizer();
    let text_engine = StubEngine::text(Arc::clone(&text_tok), "qwen4-text", "ok").build();
    let text_srv = LoadedTestServer::start(
        "qwen4-text",
        text_engine,
        text_tok,
        SessionConfig::default(),
    )
    .await;
    let missing = text_srv.post_chat(img_req).await;
    assert_eq!(missing.status, 400);
    let missing_json = missing.json();
    assert_eq!(missing_json["error"]["code"], "vision_not_supported");
    assert!(missing_json["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("<|vision_start|>"));
    text_srv.shutdown().await;

    let vis_tok = common::qwen4_vision_tokenizer();
    let vis_engine = StubEngine::text(Arc::clone(&vis_tok), "qwen4-vl", "ok").build();
    let vis_srv =
        LoadedTestServer::start("qwen4-vl", vis_engine, vis_tok, SessionConfig::default()).await;
    let no_weights = vis_srv.post_chat(img_req).await;
    assert_eq!(no_weights.status, 400);
    assert_eq!(no_weights.json()["error"]["code"], "vision_not_configured");
    vis_srv.shutdown().await;
}

#[tokio::test]
async fn session_shutdown_sends_an_error_and_done_to_an_open_sse_client() {
    let started = Arc::new(Notify::new());
    let engine = StubEngine::empty("shutdown")
        .split_gate(Vec::new(), Arc::clone(&started), None, None)
        .build();
    let srv = LoadedTestServer::start(
        "shutdown",
        engine,
        qwen_tokenizer(),
        SessionConfig::default(),
    )
    .await;
    let session = srv.state.active_session().unwrap();
    let (response, ()) = tokio::join!(srv.post_cmpl(r#"{"prompt":"hi","stream":true}"#), async {
        started.notified().await;
        session.cancel();
    });
    assert_eq!(response.status, 200);
    let sse = ParsedSse::parse(&response.body);
    assert_eq!(sse.chunks.len(), 1);
    assert_eq!(sse.chunks[0]["error"]["code"], "server_shutting_down");
    assert_eq!(response.body.matches("data: [DONE]").count(), 1);
    assert!(response.body.ends_with("data: [DONE]\n\n"));
    srv.shutdown().await;
}

#[tokio::test]
async fn strict_openai_validation_sanitized_500_and_cors_policy() {
    let err = "/private/host/weights/secret-model: device lost";
    let engine = StubEngine::failing("failing-mock", err)
        .with(|e| e.info.max_ctx = 2048)
        .build();
    let srv = LoadedTestServer::start(
        "failing-mock",
        engine,
        qwen_tokenizer(),
        SessionConfig::default(),
    )
    .await;

    srv.assert_chat_400s(&[
        (r#""temperature":"hot""#, None),
        (r#""temperature":-0.5"#, None),
        (r#""max_tokens":-5"#, None),
        (r#""top_p":2.0"#, None),
    ])
    .await;

    let r = srv
        .post_chat(r#"{"messages":[{"role":"user","content":"hi"}]}"#)
        .await;
    assert_eq!(r.status, 500);
    assert!(!r.body.contains("/private/host/weights/secret-model"));
    assert_eq!(r.json()["error"]["message"], "Internal inference error");

    assert_eq!(
        CorsPolicy::from_host_and_origins("127.0.0.1", None),
        CorsPolicy::AllowAll
    );
    assert_eq!(
        CorsPolicy::from_host_and_origins("::1", None),
        CorsPolicy::AllowAll
    );
    assert_eq!(
        CorsPolicy::from_host_and_origins("0.0.0.0", None),
        CorsPolicy::SameOrigin
    );
    assert_eq!(
        CorsPolicy::from_host_and_origins("0.0.0.0", Some("*")),
        CorsPolicy::AllowAll
    );
    let origin = axum::http::HeaderValue::from_static("https://app.example.com");
    assert_eq!(
        CorsPolicy::from_host_and_origins("0.0.0.0", Some("https://app.example.com")),
        CorsPolicy::RestrictOrigins(vec![origin])
    );
    srv.shutdown().await;
}

fn assert_unauthorized_openai_json(reply: &common::HttpReply) {
    assert_eq!(reply.status, 401, "body: {}", reply.body);
    assert_eq!(reply.header("www-authenticate"), Some("Bearer"));
    let body = reply.json();
    assert_eq!(body["error"]["type"], "authentication_error");
    assert!(body["error"]["param"].is_null());
    assert_eq!(body["error"]["code"], "invalid_api_key");
    assert_ne!(body["error"]["message"].as_str().unwrap_or(""), "");
}

#[tokio::test]
async fn bearer_auth_middleware_enforces_key_and_exempts_health() {
    let chat_body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#;

    let open_tok = qwen_tokenizer();
    let open_engine = StubEngine::text(Arc::clone(&open_tok), "open-mock", "ok").build();
    let open_srv = LoadedTestServer::start_with_api_key(
        "open-mock",
        open_engine,
        open_tok,
        SessionConfig::default(),
        None,
    )
    .await;
    assert_eq!(open_srv.get("/health").await.status, 200);
    assert_eq!(open_srv.get("/v1/models").await.status, 200);
    assert_eq!(open_srv.post_chat(chat_body).await.status, 200);
    open_srv.shutdown().await;

    let auth_tok = qwen_tokenizer();
    let auth_engine = StubEngine::text(Arc::clone(&auth_tok), "auth-mock", "ok").build();
    let auth_srv = LoadedTestServer::start_with_api_key(
        "auth-mock",
        auth_engine,
        auth_tok,
        SessionConfig::default(),
        Some("xedeek-test-secret"),
    )
    .await;

    assert_eq!(auth_srv.get("/health").await.status, 200);
    assert_unauthorized_openai_json(&auth_srv.get("/v1/models").await);
    assert_unauthorized_openai_json(&auth_srv.post_chat(chat_body).await);
    assert_unauthorized_openai_json(
        &http_tcp_with_headers(
            auth_srv.addr,
            "GET",
            "/v1/models",
            None,
            &[("authorization", "Bearer wrong-secret")],
        )
        .await,
    );
    assert_unauthorized_openai_json(
        &http_tcp_with_headers(
            auth_srv.addr,
            "GET",
            "/v1/models",
            None,
            &[("authorization", "Basic xedeek-test-secret")],
        )
        .await,
    );

    let ok_models = http_tcp_with_headers(
        auth_srv.addr,
        "GET",
        "/v1/models",
        None,
        &[("authorization", "Bearer xedeek-test-secret")],
    )
    .await;
    assert_eq!(ok_models.status, 200, "body: {}", ok_models.body);
    let ok_chat = http_tcp_with_headers(
        auth_srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(chat_body),
        &[("authorization", "Bearer xedeek-test-secret")],
    )
    .await;
    assert_eq!(ok_chat.status, 200, "body: {}", ok_chat.body);
    auth_srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ignore_eos_sets_negative_one_and_preserves_prefix_checkpoints() {
    let (tok, engine) = recording_engine("mock-eos", "AB");
    let dyn_eng: Arc<dyn InferenceEngine> = Arc::clone(&engine) as _;
    let srv = LoadedTestServer::start("mock-eos", dyn_eng, tok, SessionConfig::default()).await;

    let b1 = r#"{"model":"mock-eos","messages":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"hi"}],"max_tokens":8,"stream":false}"#;
    let b2 = r#"{"model":"mock-eos","messages":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"hi"}],"max_tokens":8,"ignore_eos":true,"stream":false}"#;
    assert_eq!(
        srv.post_chat(b1).await.ok_json()["choices"][0]["finish_reason"],
        "stop"
    );
    assert_eq!(
        srv.post_chat(b2).await.ok_json()["choices"][0]["finish_reason"],
        "length"
    );

    srv.assert_chat_400s(&[(r#""ignore_eos":"yes""#, None)])
        .await;
    let reqs = engine.requests();
    assert_eq!(
        reqs.iter().map(|r| r.eos_id).collect::<Vec<_>>(),
        vec![302, -1]
    );
    let p0 = reqs[0].cache_plan.sys_prefix_len;
    assert!(p0 > 0 && p0 == reqs[1].cache_plan.sys_prefix_len);
    srv.shutdown().await;
}

async fn verify_ttft_and_queue_wait(
    endpoint: &'static str,
    fast_body: &'static str,
    blocker_body: &'static str,
    queued_sse_body: &'static str,
) {
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(Notify::new());
    let engine = StubEngine::batches("mock-ttft", vec![vec![65, 66]])
        .barrier(entered_tx, Arc::clone(&release))
        .with(|e| {
            e.metrics = GenMetrics {
                prefill_ms: 42.5,
                decode_ms: 2.0,
                ..Default::default()
            }
        })
        .build();
    let srv = LoadedTestServer::start(
        "mock-ttft",
        engine,
        qwen_tokenizer(),
        SessionConfig::default(),
    )
    .await;

    let addr = srv.addr;
    let ns_task =
        tokio::spawn(async move { http_tcp(addr, "POST", endpoint, Some(fast_body)).await });
    assert_eq!(entered_rx.recv().await, Some(0));
    release.notify_one();
    let ns_json = ns_task.await.unwrap().ok_json();
    let ns_prefill = ns_json["timings"]["prefill_ms"].as_f64().unwrap();
    let ns_ttft = ns_json["timings"]["ttft_ms"].as_f64().unwrap();
    assert!((ns_prefill - 42.5).abs() < 1e-6 && ns_ttft > 0.0 && (ns_ttft - 42.5).abs() > 1.0);

    let blocker =
        tokio::spawn(async move { http_tcp(addr, "POST", endpoint, Some(blocker_body)).await });
    assert_eq!(entered_rx.recv().await, Some(1));
    let queued =
        tokio::spawn(async move { http_tcp(addr, "POST", endpoint, Some(queued_sse_body)).await });
    while srv.state.queued_requests() == 0 {
        tokio::task::yield_now().await;
    }
    release.notify_one();
    assert_eq!(entered_rx.recv().await, Some(2));
    release.notify_one();

    assert_eq!(blocker.await.unwrap().status, 200);
    let qr = queued.await.unwrap();
    assert_eq!(qr.status, 200);
    let u = ParsedSse::parse(&qr.body)
        .chunks
        .into_iter()
        .find(|v| v.get("timings").is_some())
        .expect("SSE timings chunk");
    let qw = u["timings"]["queue_wait_ms"].as_f64().unwrap();
    let qt = u["timings"]["ttft_ms"].as_f64().unwrap();
    let qp = u["timings"]["prefill_ms"].as_f64().unwrap();
    assert!(qw > 0.0 && qt >= qw && (qp - 42.5).abs() < 1e-6);

    let prom = srv.get("/metrics").await;
    assert_eq!(prom.status, 200);
    assert_contains_all(
        &prom.body,
        &[
            r#"xedeek_time_to_first_token_seconds_count{model="mock-ttft"} 3"#,
            r#"xedeek_request_prefill_time_seconds_count{model="mock-ttft"} 3"#,
            r#"xedeek_request_prefill_time_seconds_sum{model="mock-ttft"} 0.1275"#,
        ],
    );
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ttft_ms_tracks_arrival_to_first_token_and_queue_wait_for_chat_and_completions() {
    verify_ttft_and_queue_wait(
        "/v1/chat/completions",
        r#"{"model":"mock-ttft","messages":[{"role":"user","content":"fast"}],"stream":false}"#,
        r#"{"model":"mock-ttft","messages":[{"role":"user","content":"blocker"}],"stream":false}"#,
        r#"{"model":"mock-ttft","messages":[{"role":"user","content":"queued"}],"stream":true,"stream_options":{"include_usage":true}}"#,
    )
    .await;
    verify_ttft_and_queue_wait(
        "/v1/completions",
        r#"{"model":"mock-ttft","prompt":"fast","stream":false}"#,
        r#"{"model":"mock-ttft","prompt":"blocker","stream":false}"#,
        r#"{"model":"mock-ttft","prompt":"queued","stream":true,"stream_options":{"include_usage":true}}"#,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_non_streaming_and_streaming_raw_prompt_without_chat_template() {
    let (tok, engine) = recording_engine("mock-raw", "<think>raw</think> Hello 世界!");
    let dyn_eng: Arc<dyn InferenceEngine> = Arc::clone(&engine) as _;
    let srv = LoadedTestServer::start(
        "mock-raw",
        dyn_eng,
        Arc::clone(&tok),
        SessionConfig::default(),
    )
    .await;

    let raw_prompt = "Question: 2 + 2 =\nAnswer:";
    let expected_ids = tok.bpe().encode(raw_prompt).unwrap();

    let ns_req = json!({"model": "mock-raw", "prompt": raw_prompt, "temperature": 0.0, "max_tokens": 64, "stream": false}).to_string();
    let ns = srv.post_cmpl(&ns_req).await.ok_json();
    assert!(ns["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_json_subset(
        &ns,
        &json!({
            "object": "text_completion",
            "model": "mock-raw",
            "choices": [{"index": 0, "logprobs": null, "text": "<think>raw</think> Hello 世界!", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": expected_ids.len(), "prompt_tokens_details": {"cached_tokens": 4}}
        }),
    );

    let sj = srv
        .post_cmpl(r#"{"model":"mock-raw","prompt":["Hello"],"stop":"世界","stream":false}"#)
        .await
        .ok_json();
    assert_json_subset(
        &sj,
        &json!({"object": "text_completion", "choices": [{"text": "<think>raw</think> Hello ", "finish_reason": "stop"}]}),
    );

    let sse_req = json!({"model": "mock-raw", "prompt": raw_prompt, "stream": true, "stream_options": {"include_usage": true}}).to_string();
    let rs = srv.post_cmpl(&sse_req).await;
    assert_eq!(rs.status, 200);
    let sse = ParsedSse::parse(&rs.body);
    let streamed: String = sse
        .chunks
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert!(sse.saw_done && streamed == "<think>raw</think> Hello 世界!");
    assert_eq!(
        engine
            .requests()
            .into_iter()
            .map(|r| r.prompt_ids)
            .collect::<Vec<_>>(),
        vec![
            expected_ids.clone(),
            tok.bpe().encode("Hello").unwrap(),
            expected_ids
        ]
    );
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_ignore_eos_validation_errors_and_sanitized_500() {
    let (tok, engine) = recording_engine("mock-raw", "AB");
    let dyn_eng: Arc<dyn InferenceEngine> = Arc::clone(&engine) as _;
    let srv = LoadedTestServer::start(
        "mock-raw",
        dyn_eng,
        Arc::clone(&tok),
        SessionConfig::default(),
    )
    .await;

    let j1 = srv
        .post_cmpl(r#"{"prompt":"hi","max_tokens":8}"#)
        .await
        .ok_json();
    let j2 = srv
        .post_cmpl(r#"{"prompt":"hi","max_tokens":8,"ignore_eos":true}"#)
        .await
        .ok_json();
    assert_eq!(j1["choices"][0]["finish_reason"], "stop");
    assert_eq!(j2["choices"][0]["finish_reason"], "length");
    assert_eq!(
        engine
            .requests()
            .iter()
            .map(|r| r.eos_id)
            .collect::<Vec<_>>(),
        vec![302, -1]
    );

    srv.assert_cmpl_400s(&[
        ("{bad", None),
        (r#"{"prompt":""}"#, None),
        (r#"{"prompt":["a","b"]}"#, None),
        (r#"{"prompt":"hi","echo":true}"#, None),
        (r#"{"prompt":"hi","temperature":-0.5}"#, None),
        (r#"{"prompt":"hi","top_p":1.5}"#, None),
        (r#"{"prompt":"hi","min_p":1.2}"#, None),
        (r#"{"prompt":"hi","max_tokens":0}"#, None),
    ])
    .await;
    srv.shutdown().await;

    let err = "/private/host/weights/secret-model: device lost";
    let fail_eng = StubEngine::failing("failing-mock", err)
        .with(|e| e.info.max_ctx = 2048)
        .build();
    let fail_srv =
        LoadedTestServer::start("failing-mock", fail_eng, tok, SessionConfig::default()).await;
    let r500 = fail_srv.post_cmpl(r#"{"prompt":"hi"}"#).await;
    assert_eq!(r500.status, 500);
    assert!(!r500.body.contains("/private/host/weights/secret-model"));
    assert_eq!(r500.json()["error"]["message"], "Internal inference error");

    let rsse = fail_srv.post_cmpl(r#"{"prompt":"hi","stream":true}"#).await;
    assert_eq!(rsse.status, 200);
    assert!(!rsse.body.contains("/private/host/weights/secret-model"));
    assert!(rsse.body.contains("Internal inference error"));
    fail_srv.shutdown().await;
}

#[tokio::test]
async fn logprobs_and_response_format_end_to_end_http_and_sse() {
    let tok = qwen_tokenizer();
    let engine = StubEngine::format_logprobs(Arc::clone(&tok), "mock-logprob").build();
    let dyn_eng: Arc<dyn InferenceEngine> = Arc::clone(&engine) as _;
    let srv = LoadedTestServer::start("mock-logprob", dyn_eng, tok, SessionConfig::default()).await;

    srv.assert_chat_400s(&[
        (r#""top_logprobs":2"#, Some("invalid_logprobs")),
        (r#""logprobs":true,"top_logprobs":21"#, Some("invalid_logprobs")),
        (r#""response_format":{"type":"json_schema"}"#, Some("invalid_response_format")),
        (r#""response_format":{"type":"json_schema","json_schema":{"name":"   ","schema":{"type":"object"}}}"#, Some("invalid_response_format")),
        (r#""response_format":{"type":"json_schema","json_schema":{"name":"bad_schema","schema":[1,2,3]}}"#, Some("invalid_response_format")),
        (r##""response_format":{"type":"json_schema","json_schema":{"name":"bad_ref","schema":{"$ref":"#/$defs/DoesNotExist"}}}"##, Some("invalid_response_format")),
    ])
    .await;
    srv.assert_cmpl_400s(&[(r#"{"prompt":"hi","logprobs":25}"#, Some("invalid_logprobs"))])
        .await;

    let b1 = r#"{"model":"mock-logprob","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"stream":false}"#;
    let v = srv.post_chat(b1).await.ok_json();
    assert_eq!(v["choices"][0]["message"]["content"], "Hi");
    let lps = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lps.len(), 2);
    assert_json_subset(
        &v["choices"][0]["logprobs"]["content"],
        &json!([
            {"token": "H", "bytes": [72], "top_logprobs": [{"token": "H"}, {"token": "?"}]},
            {"token": "i", "bytes": [105]}
        ]),
    );
    assert!(lps[0]["logprob"].as_f64().unwrap() <= 0.0);
    assert_eq!(lps[0]["top_logprobs"].as_array().unwrap().len(), 2);

    let b2 = r#"{"model":"mock-logprob","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"response_format":{"type":"json_object"},"stream":true}"#;
    let chat_sse_lps: Vec<Value> = srv
        .post_chat_sse(b2)
        .await
        .chunks
        .into_iter()
        .filter_map(|c| c["choices"][0]["logprobs"]["content"].as_array().cloned())
        .flatten()
        .collect();
    assert_eq!(chat_sse_lps.len(), r#"{"ok":true}"#.len());
    assert_eq!(chat_sse_lps[0]["token"], "{");
    assert_eq!(chat_sse_lps[0]["top_logprobs"].as_array().unwrap().len(), 2);

    let expected_schema = json!({"type": "object", "properties": {"answer": {"type": "integer"}, "ok": {"type": "boolean"}}, "required": ["answer", "ok"], "additionalProperties": false});
    let schema_req = json!({"model": "mock-logprob", "messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "answer_payload", "description": "Structured answer", "strict": true, "schema": expected_schema}}, "stream": false}).to_string();
    let sr = srv.post_chat(&schema_req).await.ok_json();
    assert_eq!(
        sr["choices"][0]["message"]["content"],
        r#"{"answer":42,"ok":true}"#
    );

    let c1 = r#"{"model":"mock-logprob","prompt":"hello","logprobs":2,"stream":false}"#;
    let v = srv.post_cmpl(c1).await.ok_json();
    let lp = &v["choices"][0]["logprobs"];
    assert_json_subset(
        &v["choices"][0],
        &json!({"text": "Hi", "logprobs": {"tokens": ["H", "i"], "text_offset": [0, 1]}}),
    );
    assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(lp["top_logprobs"].as_array().unwrap().len(), 2);
    assert!(lp["top_logprobs"][0].get("H").is_some() && lp["top_logprobs"][0].get("?").is_some());

    let c2 = r#"{"model":"mock-logprob","prompt":"hello","logprobs":2,"stream":true}"#;
    let r = srv.post_cmpl(c2).await;
    assert_eq!(r.status, 200);
    let text_lp: Vec<Value> = ParsedSse::parse(&r.body)
        .chunks
        .into_iter()
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .map(|c| c["choices"][0]["logprobs"].clone())
        .collect();
    assert_eq!(text_lp.len(), 2);
    assert_json_subset(
        &Value::Array(text_lp),
        &json!([{"tokens": ["H"], "text_offset": [0]}, {"tokens": ["i"], "text_offset": [1]}]),
    );

    let reqs = engine.requests();
    let fmts: Vec<_> = reqs
        .iter()
        .map(|r| r.sampling.response_format.clone())
        .collect();
    assert_eq!(
        fmts,
        vec![
            ResponseFormatMode::Text,
            ResponseFormatMode::JsonObject,
            ResponseFormatMode::JsonSchema(expected_schema),
            ResponseFormatMode::Text,
            ResponseFormatMode::Text,
        ]
    );
    let lps: Vec<_> = reqs.iter().map(|r| r.sampling.logprobs).collect();
    assert_eq!(lps, vec![Some(2), Some(2), None, Some(2), Some(2)]);
    srv.shutdown().await;
}

struct GateVisionBackend {
    cfg: VisionConfig,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl VisionBackend for GateVisionBackend {
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
        Ok(self.cfg.clone())
    }

    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
        cancel: CancellationToken,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        self.entered.notify_one();
        tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(VisionBackendError::Cancelled),
            () = self.release.notified() => {}
        }
        let mut out = Vec::with_capacity(images.len());
        for img in &images {
            let hdr = inspect_image_header(img, &self.cfg)?;
            out.push(VisionEmbedding {
                embeddings_f16: Arc::from(vec![0u16; hdr.num_tokens * 4]),
                num_tokens: hdr.num_tokens,
                grid_thw: hdr.grid_thw,
                encode_ms: 0.1,
            });
        }
        Ok(out)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cpu_vit_encode_holds_zero_gpu_slots_allowing_concurrent_text_and_ready() {
    const PNG_64X64_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAC0lEQVR4AQEAAP//AAAAAYnWrl8AAAAASUVORK5CYII=";

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut cfg = VisionConfig::default_standard_vit();
    cfg.min_pixels = 32 * 32;
    let vision: Arc<dyn VisionBackend> = Arc::new(GateVisionBackend {
        cfg,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });

    let tok = common::qwen4_vision_tokenizer();
    let engine = StubEngine::text(Arc::clone(&tok), "qwen4-vl-e2e", "ok").build();
    let session_cfg = SessionConfig {
        max_batch_size: 1,
        fail_fast_on_full: true,
        ..SessionConfig::default()
    };
    let srv =
        LoadedTestServer::start_with_vision("qwen4-vl-e2e", engine, tok, session_cfg, Some(vision))
            .await;

    let addr = srv.addr;
    let mm_body = json!({
        "model": "qwen4-vl-e2e",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": PNG_64X64_DATA_URL}},
            {"type": "text", "text": "Describe"}
        ]}],
        "stream": false
    })
    .to_string();
    let mm_task = tokio::spawn(async move {
        http_tcp(addr, "POST", "/v1/chat/completions", Some(&mm_body)).await
    });
    entered.notified().await;

    // While CPU ViT is paused in-flight, the single GPU slot remains free for /ready and text chat.
    assert_json_subset(
        &srv.get("/ready").await.ok_json(),
        &json!({"status": "ready", "max_batch_size": 1, "available_slots": 1}),
    );
    let text_reply = srv
        .post_chat(r#"{"model":"qwen4-vl-e2e","messages":[{"role":"user","content":"ping"}],"stream":false}"#)
        .await;
    assert_eq!(text_reply.status, 200);
    assert_eq!(text_reply.json()["choices"][0]["message"]["content"], "ok");

    release.notify_one();
    let mm_reply = mm_task.await.unwrap();
    assert_eq!(mm_reply.status, 200);
    assert_eq!(mm_reply.json()["choices"][0]["message"]["content"], "ok");
    assert_eq!(srv.get("/ready").await.ok_json()["available_slots"], 1);
    srv.shutdown().await;
}
